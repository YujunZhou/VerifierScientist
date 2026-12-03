"""Drive the verl-0.8 tool binding end to end without a GPU.

Counterpart of test_verl_binding.py for the agent-loop lifecycle: tools load
through verl 0.8's ``initialize_tools_from_config`` from the *_v08 tool
configs, each simulated tool call goes create -> execute(agent_data) ->
release exactly as ``tool_agent_loop._call_tool`` does, and the dump refreshed
by the last call is claimed by the reward function.

Run with the verl08 env and VERL_ROOT pointed at its site-packages:
  VERL_ROOT=$ENV/lib/python3.11/site-packages \
    $ENV/bin/python tests/test_verl_binding_v08.py --domain healthcare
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


class FakeAgentData:
    """The one attribute of AgentData the tool relies on."""

    def __init__(self, request_id: str):
        self.request_id = request_id


def _load_rows(parquet: Path) -> list[dict]:
    import pandas as pd

    df = pd.read_parquet(parquet)
    return df.to_dict("records")


async def call_tool(tool, tools_kwargs: dict, agent_data, parameters: dict):
    """One tool call, exactly as tool_agent_loop._call_tool drives it."""
    kw = tools_kwargs.get(tool.name, {})
    if hasattr(kw, "items"):
        kw = dict(kw)
    instance_id, _ = await tool.create(create_kwargs=dict(kw.get("create_kwargs", {})))
    try:
        response, reward, metrics = await tool.execute(
            instance_id, parameters, agent_data=agent_data
        )
    finally:
        await tool.release(instance_id)
    return response, reward, metrics


async def run_case(row: dict, tools_by_name: dict, request_id: str) -> dict:
    from ha_verl.registry import REGISTRY
    from ha_verl.tool_schema import DELEGATE_TOOL_NAME

    extra = row["extra_info"]
    tools_kwargs = extra["tools_kwargs"]
    task_id = extra["task_id"]
    agent_data = FakeAgentData(request_id)

    calls: list[tuple[str, str]] = []

    # 1. Delegation (spoke endpoint unset -> configured-error string, but the
    #    episode is created lazily on this first call and events are recorded).
    spoke = extra["spoke_roles"][0]
    resp, reward, metrics = await call_tool(
        tools_by_name[DELEGATE_TOOL_NAME], tools_kwargs, agent_data,
        {"agent_name": spoke, "task": "Handle your part."},
    )
    text = resp.text if hasattr(resp, "text") else str(resp)
    assert hasattr(resp, "text"), f"execute must return ToolResponse, got {type(resp)}"
    assert reward == 0.0
    calls.append((DELEGATE_TOOL_NAME, text[:60]))

    episode = REGISTRY.get(request_id)
    assert episode is not None, "episode was not created on first execute"
    assert episode.task_id == task_id

    # 2. Alias for a role this task lacks -> baseline "Unknown agent" text.
    absent = next(
        (n for n in tools_kwargs if n not in extra["spoke_roles"]
         and n != DELEGATE_TOOL_NAME
         and n not in {t.name for t in episode.catalog.tools}),
        None,
    )
    if absent is not None:
        resp, _, _ = await call_tool(tools_by_name[absent], tools_kwargs, agent_data, {"task": "hi"})
        assert "Unknown agent" in resp.text, f"expected Unknown agent, got {resp.text!r}"
        calls.append((absent, resp.text[:60]))

    # 3. A real domain tool, called as the hub.
    domain_tool = sorted(t.name for t in episode.catalog.tools)[0]
    resp, _, _ = await call_tool(
        tools_by_name[domain_tool], tools_kwargs, agent_data,
        {k: "SMOKE" for k in episode._tool_defs[domain_tool].params},
    )
    calls.append((domain_tool, resp.text[:60]))

    n_actions = len(episode.action_sink.actions)

    # 4. No end-of-trajectory hook exists in 0.8: the episode must still be
    #    alive, and the last call's snapshot must already be on disk.
    assert REGISTRY.get(request_id) is not None, "episode must outlive per-call release"
    from ha_verl.persist import find_dumps
    dumps = [p for p in find_dumps(task_id) if not p.name.endswith(".used.json")]
    assert dumps, "no snapshot dump on disk after tool calls"

    # 5. Driver side: reward fn claims the dump and rescores (loaded by file
    #    path, as verl does).
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "custom_module", str(ROOT / "ha_verl" / "reward.py")
    )
    reward_mod = importlib.util.module_from_spec(spec)
    sys.modules["custom_module"] = reward_mod
    spec.loader.exec_module(reward_mod)

    score = reward_mod.compute_score(
        data_source=row["data_source"],
        solution_str=f"Final summary for {task_id}.",
        ground_truth=row["reward_model"]["ground_truth"],
        extra_info=extra,
    )
    return {"task_id": task_id, "n_actions": n_actions, "calls": calls, "score": score}


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "test"))
    ap.add_argument("--tool-config-dir", default=str(ROOT / "data" / "test_v08"))
    ap.add_argument("--domain", default=None, help="default: every domain in the manifest")
    ap.add_argument("--per-domain", type=int, default=1)
    args = ap.parse_args()

    from ha_verl.paths import ensure_verl_importable

    ensure_verl_importable()
    import verl
    assert not verl.__version__.startswith("0.4"), (
        f"resolved old verl {verl.__version__}; set VERL_ROOT to the verl08 site-packages"
    )
    from verl.tools.tool_registry import initialize_tools_from_config

    data_dir = Path(args.data_dir)
    cfg_dir = Path(args.tool_config_dir)
    manifest = json.load(open(data_dir / "manifest.json"))
    domains = [d for d in manifest["domains"]
               if args.domain is None or d["domain"] == args.domain]
    if not domains:
        raise SystemExit(f"no such domain in {data_dir}/manifest.json")

    tmp = tempfile.mkdtemp(prefix="ha_verl_v08_test_")
    os.environ["HA_EPISODE_DIR"] = str(Path(tmp) / "episodes")
    os.environ["HA_RESULTS_DIR"] = str(Path(tmp) / "results")

    failures = []
    for entry in domains:
        domain = entry["domain"]
        tool_config = cfg_dir / f"{domain}_tool_config.yaml"
        tools = initialize_tools_from_config(str(tool_config))
        tools_by_name = {t.name: t for t in tools}
        assert len(tools_by_name) == entry["n_tools"], (
            f"{domain}: {len(tools_by_name)} tools loaded, expected {entry['n_tools']}"
        )
        from ha_verl.tool_v08 import HarnessAuditToolV08
        assert all(isinstance(t, HarnessAuditToolV08) for t in tools), "wrong tool class"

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
