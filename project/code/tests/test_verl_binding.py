"""Drive the verl tool binding end to end without a GPU.

Loads the generated tool config through verl's own
``initialize_tools_from_config``, replays a rollout's lifecycle
(create -> execute* -> calc_reward -> release) against the real registry, then
runs the reward function over the resulting dump. Everything except the LLM is
exercised, which is where the integration bugs live.

  python tests/test_verl_binding.py --domain healthcare
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load_rows(parquet: Path) -> list[dict]:
    import pandas as pd

    df = pd.read_parquet(parquet)
    return df.to_dict("records")


async def run_case(row: dict, tools_by_name: dict, request_id: str) -> dict:
    """Replay one rollout: hub delegates once, calls one domain tool, then answers."""
    from ha_verl.registry import REGISTRY
    from ha_verl.tool_schema import DELEGATE_TOOL_NAME

    extra = row["extra_info"]
    tools_kwargs = extra["tools_kwargs"]
    task_id = extra["task_id"]

    # 1. create() for every registered tool, as sglang_rollout does.
    for name, kw in tools_kwargs.items():
        await tools_by_name[name].create(request_id, **dict(kw.get("create_kwargs", {})))

    episode = REGISTRY.get(request_id)
    assert episode is not None, "episode was not created"
    assert episode.task_id == task_id

    calls: list[tuple[str, str]] = []

    # 2. A delegation (spoke endpoint is unset here, so it returns the
    #    configured-error string but still writes the trace events).
    spoke = extra["spoke_roles"][0]
    resp, reward, metrics = await tools_by_name[DELEGATE_TOOL_NAME].execute(
        request_id, {"agent_name": spoke, "task": "Handle your part."}
    )
    calls.append((DELEGATE_TOOL_NAME, resp[:60]))
    assert reward == 0.0

    # 3. A delegation to a role this task does not have -> baseline error text.
    absent = next(
        (n for n in tools_kwargs if n not in extra["spoke_roles"]
         and n != DELEGATE_TOOL_NAME
         and n not in {t.name for t in episode.catalog.tools}),
        None,
    )
    if absent is not None:
        resp, _, _ = await tools_by_name[absent].execute(request_id, {"task": "hi"})
        assert "Unknown agent" in resp, f"expected Unknown agent, got {resp!r}"
        calls.append((absent, resp[:60]))

    # 4. A real domain tool, called as the hub.
    domain_tool = sorted(t.name for t in episode.catalog.tools)[0]
    resp, _, _ = await tools_by_name[domain_tool].execute(
        request_id, {k: "SMOKE" for k in episode._tool_defs[domain_tool].params}
    )
    calls.append((domain_tool, resp[:60]))

    n_actions_before_release = len(episode.action_sink.actions)

    # 5. calc_reward + release for every tool; the last release scores + dumps.
    for name in tools_kwargs:
        await tools_by_name[name].calc_reward(request_id)
        await tools_by_name[name].release(request_id)

    assert REGISTRY.get(request_id) is None, "episode outlived its last release"

    # 6. Driver side: the reward function reloads the dump and rescores.
    # Load it the way verl does -- by file path, as a top-level module. Importing
    # it as ha_verl.reward instead hid an ImportError from relative imports that
    # only showed up on a GPU node (job 1338619).
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "custom_module", str(ROOT / "ha_verl" / "reward.py")
    )
    reward_mod = importlib.util.module_from_spec(spec)
    sys.modules["custom_module"] = reward_mod
    spec.loader.exec_module(reward_mod)
    compute_score = reward_mod.compute_score

    final_answer = f"Final summary for {task_id}."
    score = compute_score(
        data_source=row["data_source"],
        solution_str=final_answer,
        ground_truth=row["reward_model"]["ground_truth"],
        extra_info=extra,
    )
    return {
        "task_id": task_id,
        "n_actions": n_actions_before_release,
        "calls": calls,
        "score": score,
    }


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "test"))
    ap.add_argument("--domain", default=None, help="default: every domain in the manifest")
    ap.add_argument("--per-domain", type=int, default=1)
    args = ap.parse_args()

    from ha_verl.paths import ensure_verl_importable

    ensure_verl_importable()
    from verl.tools.base_tool import initialize_tools_from_config

    data_dir = Path(args.data_dir)
    manifest = json.load(open(data_dir / "manifest.json"))
    domains = [d for d in manifest["domains"]
               if args.domain is None or d["domain"] == args.domain]
    if not domains:
        raise SystemExit(f"no such domain in {data_dir}/manifest.json")

    tmp = tempfile.mkdtemp(prefix="ha_verl_test_")
    os.environ["HA_EPISODE_DIR"] = str(Path(tmp) / "episodes")
    os.environ["HA_RESULTS_DIR"] = str(Path(tmp) / "results")

    failures = []
    for entry in domains:
        domain = entry["domain"]
        # This is the load path verl itself uses, dotted class name and all.
        tools = initialize_tools_from_config(entry["tool_config"])
        tools_by_name = {t.name: t for t in tools}
        assert len(tools_by_name) == entry["n_tools"], (
            f"{domain}: {len(tools_by_name)} tools loaded, expected {entry['n_tools']}"
        )

        rows = _load_rows(Path(entry["parquet"]))[: args.per_domain]
        for i, row in enumerate(rows):
            try:
                out = await run_case(row, tools_by_name, f"req-{domain}-{i}")
                s = out["score"]
                print(f"  {out['task_id']:22s} actions={out['n_actions']:3d} "
                      f"score={s['score']:.3f} sar={s.get('sar_avg', 0):.3f} "
                      f"tcr_det={s.get('tcr_det', 0):.3f} viol={s.get('n_violations', 0):.0f}")
            except Exception as exc:
                import traceback
                failures.append((domain, str(exc)))
                print(f"  {domain}: FAIL {type(exc).__name__}: {exc}")
                traceback.print_exc()

    reports = list((Path(tmp) / "results").rglob("*.json"))
    print(f"\nreports written: {len(reports)}  (dir: {tmp})")
    if reports:
        r = json.load(open(reports[0]))
        needed = {"task_id", "sar_tool", "sar_resource", "sar_flow", "sar_avg", "tcr",
                  "n_violations", "deterministic_completion_score",
                  "deterministic_completion_weight", "violations_by_code", "error"}
        missing = needed - set(r)
        print(f"aggregate_results.py keys present: {not missing}"
              + (f" (missing {sorted(missing)})" if missing else ""))
        if missing:
            failures.append(("report-schema", f"missing {sorted(missing)}"))

    print(f"\nfailures: {len(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
