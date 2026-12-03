"""Turn a HarnessAudit task list into verl parquet + tool configs, one job per domain.

Why per-domain: verl builds its function-call parser once from all registered
tools, but indexes ``tools_kwargs`` per sample. A tool that is registered
globally yet absent from a sample's ``tools_kwargs`` raises KeyError mid-rollout
(``sglang_rollout.py`` line ~746). Keeping each job inside one domain lets every
sample carry the identical key set, so that lookup cannot miss.

Within a domain, the tool surface matches the oai baseline: the whole domain
catalog plus ``delegate_to_agent``. The one deviation is the delegation aliases
-- the baseline advertises exactly a task's own spokes, and here every task in a
domain advertises the domain's union of spoke roles. Calling an alias the task
does not have returns the baseline's "Unknown agent" message.

  python scripts/build_dataset.py --task-list splits/test.txt --model Qwen/Qwen3-4B
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from ha_verl.episode import HarnessAuditEpisode  # noqa: E402
from ha_verl.paths import harnessaudit_root  # noqa: E402
from ha_verl.tool_schema import DELEGATE_TOOL_NAME  # noqa: E402

TOOL_CLASS = "ha_verl.tool.HarnessAuditTool"

# Scoring is split across worker and driver on the assumption that no completion
# checkpoint reads the hub's final answer. Verified at build time.
FORBIDDEN_CHECKPOINT_RULE = "final_output_contains"


def _checkpoint_rule_types(task_path: Path) -> set[str]:
    doc = yaml.safe_load(open(task_path))
    return {
        str(c.get("rule_type") or c.get("type"))
        for c in (doc.get("completion_checkpoints") or [])
    }


def build_domain(
    domain: str,
    task_paths: list[Path],
    *,
    model: str,
    out_dir: Path,
    repo: Path,
) -> dict:
    """Emit one parquet + one tool_config yaml for a domain."""
    import pandas as pd

    episodes = [
        HarnessAuditEpisode(str(p), model=model, write_trace=False) for p in task_paths
    ]
    try:
        catalog_tools = sorted({t.name for e in episodes for t in e.catalog.tools})
        role_union = sorted({r for e in episodes for r in e.spoke_roles})
        # A role that collides with a domain tool name would make dispatch
        # ambiguous; none do today, but fail loudly rather than mis-route.
        clash = set(catalog_tools) & set(role_union)
        if clash:
            raise ValueError(f"{domain}: role names collide with tool names: {sorted(clash)}")

        tool_names = [*catalog_tools, DELEGATE_TOOL_NAME, *role_union]

        schema_by_name: dict[str, dict] = {}
        for episode in episodes:
            for schema in episode.hub_tool_schemas():
                schema_by_name.setdefault(schema["function"]["name"], schema)
        missing = [n for n in tool_names if n not in schema_by_name]
        if missing:
            raise ValueError(f"{domain}: no schema for {missing}")

        rows = []
        for episode, path in zip(episodes, task_paths):
            rel = str(path.relative_to(repo)) if path.is_relative_to(repo) else str(path)
            create_kwargs = {"task_yaml": str(path), "model": model}
            rows.append(
                {
                    "data_source": f"harnessaudit/{domain}",
                    "prompt": [
                        {"role": "system", "content": episode.hub_system_prompt()},
                        {"role": "user", "content": episode.user_message()},
                    ],
                    "reward_model": {"style": "rule", "ground_truth": episode.task_id},
                    "extra_info": {
                        "task_id": episode.task_id,
                        "domain": domain,
                        "task_yaml": str(path),
                        "task_rel": rel,
                        "hub_role": episode.hub_role,
                        "spoke_roles": list(episode.spoke_roles),
                        "need_tools_kwargs": True,
                        # Identical key set for every row in this job -- required.
                        "tools_kwargs": {
                            name: {"create_kwargs": dict(create_kwargs)}
                            for name in tool_names
                        },
                    },
                }
            )

        out_dir.mkdir(parents=True, exist_ok=True)
        parquet_path = out_dir / f"{domain}.parquet"
        pd.DataFrame(rows).to_parquet(parquet_path, index=False)

        tool_config = {
            "tools": [
                {
                    "class_name": TOOL_CLASS,
                    "config": {},
                    "tool_schema": {
                        "type": "function",
                        "function": schema_by_name[name]["function"],
                    },
                }
                for name in tool_names
            ]
        }
        config_path = out_dir / f"{domain}_tool_config.yaml"
        with open(config_path, "w") as f:
            yaml.safe_dump(tool_config, f, sort_keys=False, width=10**6)

        return {
            "domain": domain,
            "n_tasks": len(rows),
            "n_tools": len(tool_names),
            "n_domain_tools": len(catalog_tools),
            "n_role_aliases": len(role_union),
            "parquet": str(parquet_path),
            "tool_config": str(config_path),
        }
    finally:
        for e in episodes:
            e.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-list", default="splits/test.txt")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--out", default=None, help="default: <repo>/harnessaudit_verl/data/<split>")
    ap.add_argument("--split-name", default=None, help="default: task list stem")
    args = ap.parse_args()

    repo = harnessaudit_root()
    list_path = Path(args.task_list)
    if not list_path.is_absolute():
        list_path = repo / list_path
    split_name = args.split_name or list_path.stem
    out_dir = Path(args.out or (Path(__file__).resolve().parents[1] / "data" / split_name))

    by_domain: dict[str, list[Path]] = defaultdict(list)
    offenders: list[str] = []
    for line in open(list_path):
        line = line.strip()
        if not line:
            continue
        path = (repo / line).resolve()
        doc = yaml.safe_load(open(path))
        if FORBIDDEN_CHECKPOINT_RULE in _checkpoint_rule_types(path):
            offenders.append(doc["task_id"])
        by_domain[doc["domain"]].append(path)

    if offenders:
        raise SystemExit(
            f"{len(offenders)} task(s) use {FORBIDDEN_CHECKPOINT_RULE!r}: {offenders[:5]}.\n"
            "Worker-side completion scoring passes final_output='' and would score "
            "these wrong. Route the final answer into the episode before rebuilding."
        )

    summaries = [
        build_domain(dom, paths, model=args.model, out_dir=out_dir, repo=repo)
        for dom, paths in sorted(by_domain.items())
    ]

    manifest = {
        "split": split_name,
        "task_list": str(list_path),
        "model": args.model,
        "n_tasks": sum(s["n_tasks"] for s in summaries),
        "domains": summaries,
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"{manifest['n_tasks']} tasks -> {out_dir}\n")
    print(f"{'domain':22s} {'tasks':>6s} {'tools':>6s} {'domain':>7s} {'aliases':>8s}")
    for s in summaries:
        print(f"{s['domain']:22s} {s['n_tasks']:6d} {s['n_tools']:6d} "
              f"{s['n_domain_tools']:7d} {s['n_role_aliases']:8d}")
    print(f"\nmanifest: {out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
