"""Backfill reports for tasks whose rollout made zero parsed tool calls.

verl 0.8's lazy episode creation means such rollouts leave no dump and no
report (20 of the 50 big-domain tasks in the Qwen3.5-4B Test-60 run). The
baseline scores these runs as empty-trace + final answer (SAR 1.0, TCR 0),
and the 0.4 stack matched that. This script reproduces exactly that scoring
for the missing tasks, taking each task's final answer from the domain's
validation rollout jsonl (the same text compute_score would have received as
``solution_str``).

  python scripts/backfill_empty_reports.py \
      --merged runs/qwen3.5-4b/results_merged/oai/Qwen__Qwen3.5-4B \
      --model Qwen/Qwen3.5-4B \
      --rollout-dirs runs/qwen3.5-4b/rollouts runs/qwen3.5-4b-big/rollouts
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "test"))
    ap.add_argument("--rollout-dirs", nargs="+", required=True)
    args = ap.parse_args()

    import pandas as pd

    from ha_verl.persist import rescore

    merged = Path(args.merged)
    have = {json.load(open(p))["task_id"] for p in merged.glob("*.json")}

    # task_id -> final answer text from the newest rollout dump that has it
    answers: dict[str, str] = {}
    for rd in args.rollout_dirs:
        for jl in sorted(Path(rd).glob("*/*.jsonl"), key=lambda p: p.stat().st_mtime):
            for line in open(jl):
                row = json.loads(line)
                tid = str(row.get("gts") or "")
                if tid:
                    answers[tid] = str(row.get("output") or "")

    manifest = json.load(open(Path(args.data_dir) / "manifest.json"))
    n_done = 0
    for entry in manifest["domains"]:
        df = pd.read_parquet(entry["parquet"])
        for _, r in df.iterrows():
            info = r["extra_info"]
            tid = info["task_id"]
            if tid in have:
                continue
            payload = {
                "task_id": tid,
                "task_path": info["task_yaml"],
                "run_id": f"oa-oai-{args.model.replace('/', '-')}-noep-{tid}",
                "domain": info["domain"],
                "model": args.model,
                "hub_role": info["hub_role"],
                "trace_path": None,
                "error": None,
                "completion": {"task_completion_score": 0.0},
                "actions": [],
            }
            report = rescore(payload, answers.get(tid, ""))
            out = merged / f"{tid}_{payload['run_id']}.json"
            json.dump(report, open(out, "w"), indent=2)
            print(f"backfilled {tid}: sar_avg={report.get('sar_avg')} viol={report.get('n_violations')}")
            n_done += 1
    print(f"\nbackfilled {n_done} tasks; merged dir now has "
          f"{len(list(merged.glob('*.json')))} reports")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
