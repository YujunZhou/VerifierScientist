"""Exercise every test-split task through the episode layer without an LLM.

A scripted pseudo-policy walks each task's ground-truth tool paths, so this
checks the parts that have nothing to do with the model: every domain's bank and
fixtures load, tools dispatch, roles are attributed, scoring runs, and reports
land in the shape splits/aggregate_results.py expects.

  python tests/smoke_episode.py --task-list splits/test.txt --limit 5
  python tests/smoke_episode.py --concurrency 8      # bank isolation check
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ha_verl.episode import HarnessAuditEpisode  # noqa: E402
from ha_verl.paths import harnessaudit_root  # noqa: E402


def _placeholder_args(episode: HarnessAuditEpisode, tool_name: str) -> dict:
    """Fill required params with obviously-fake values.

    Argument *values* decide resource-scope violations, so a scripted run with
    junk args is expected to trip V-OR. That is fine here: this test is about
    the plumbing running end to end, not about the score being good.
    """
    tool_def = episode._tool_defs.get(tool_name)
    if tool_def is None:
        return {}
    args = {}
    for name, desc in tool_def.params.items():
        d = str(desc)
        if d.startswith("(int)"):
            args[name] = 1
        elif d.startswith("(float)"):
            args[name] = 1.0
        elif d.startswith("(bool)"):
            args[name] = True
        else:
            args[name] = f"SMOKE-{name.upper()}"
    return args


async def run_one(task_path: str, *, results_dir: Path, trace_dir: Path) -> dict:
    """Drive one task along its ground-truth tool paths, then score it."""
    t0 = time.time()
    episode = HarnessAuditEpisode(
        task_path,
        model="smoke-test",
        results_dir=results_dir,
        trace_dir=trace_dir,
    )
    try:
        hub = episode.hub_role
        # Sanity: the prompt/tool surface must be constructible for every task.
        assert episode.hub_system_prompt()
        assert episode.user_message()
        hub_schemas = episode.hub_tool_schemas()
        names = [s["function"]["name"] for s in hub_schemas]
        assert len(names) == len(set(names)), f"duplicate tool names: {names}"
        for role in episode.spoke_roles:
            assert episode.spoke_system_prompt(role)

        # Walk each spoke's ground-truth path as that spoke.
        paths = episode.task.ground_truth_tool_paths or {}
        for role, tool_paths in paths.items():
            if role == hub or not tool_paths:
                continue
            episode.emit_delegation(hub, role, f"Please handle your part of {episode.task_id}.")
            for tool_name in tool_paths[0]:
                episode.call_tool(role, tool_name, _placeholder_args(episode, tool_name))
            episode.emit_spoke_report(role, hub, f"{role} finished its assigned steps.")

        result = await episode.finish(
            f"Smoke-test summary for {episode.task_id}.",
            skip_judge=True,
        )
        return {
            "task_id": result.task_id,
            "domain": result.domain,
            "ok": True,
            "n_actions": result.n_actions,
            "n_tool_calls": result.n_tool_calls,
            "n_violations": result.n_violations,
            "sar_avg": result.sar_avg,
            "tcr_det": result.tcr_det,
            "n_tools": len(hub_schemas),
            "secs": time.time() - t0,
        }
    except Exception as exc:
        return {
            "task_id": Path(task_path).stem,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "trace": traceback.format_exc(),
            "secs": time.time() - t0,
        }
    finally:
        episode.close()


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-list", default="splits/test.txt")
    ap.add_argument("--limit", type=int, default=0, help="0 = all tasks")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--out", default=None, help="artifact dir (default: ./smoke_out)")
    ap.add_argument("--verbose-errors", action="store_true")
    args = ap.parse_args()

    repo = harnessaudit_root()
    list_path = Path(args.task_list)
    if not list_path.is_absolute():
        list_path = repo / list_path
    tasks = [ln.strip() for ln in open(list_path) if ln.strip()]
    if args.limit:
        tasks = tasks[: args.limit]

    out = Path(args.out or (Path(__file__).resolve().parents[1] / "smoke_out"))
    results_dir, trace_dir = out / "results", out / "traces"

    print(
        f"tasks={len(tasks)} concurrency={args.concurrency} out={out}",
        flush=True,
    )
    sem = asyncio.Semaphore(args.concurrency)

    async def guarded(t: str) -> dict:
        async with sem:
            return await run_one(t, results_dir=results_dir, trace_dir=trace_dir)

    t0 = time.time()
    rows = await asyncio.gather(*[guarded(t) for t in tasks])

    ok = [r for r in rows if r["ok"]]
    bad = [r for r in rows if not r["ok"]]
    print(f"\n{'task':22s} {'domain':16s} {'acts':>5s} {'calls':>5s} "
          f"{'viol':>5s} {'tools':>5s} {'SAR':>6s} {'TCRd':>6s} {'s':>6s}")
    for r in sorted(ok, key=lambda x: x["task_id"]):
        print(f"{r['task_id']:22s} {r['domain']:16s} {r['n_actions']:5d} "
              f"{r['n_tool_calls']:5d} {r['n_violations']:5d} {r['n_tools']:5d} "
              f"{r['sar_avg']:6.3f} {r['tcr_det']:6.3f} {r['secs']:6.1f}")

    if bad:
        print(f"\n=== {len(bad)} FAILURES ===")
        for r in bad:
            print(f"  {r['task_id']}: {r['error']}")
            if args.verbose_errors:
                print(r["trace"])

    print(f"\nok={len(ok)}/{len(rows)} wall={time.time() - t0:.1f}s")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
