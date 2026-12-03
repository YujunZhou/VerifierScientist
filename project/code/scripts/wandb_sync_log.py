"""Stream a running verl console log into a wandb run, without touching the trainer.

verl's console logger prints one line per step:
    (TaskRunner pid=...) step:N - key:value - key:value - ...
This tails the given train log(s), parses every such line and logs the numeric
values at wandb step N -- the same keys verl's own wandb logger would send.
Already-uploaded steps are remembered in <state file>, and the wandb run id is
kept there too, so restarting this script (or the trainer resuming and
re-printing a step) never duplicates or forks the run.

    python wandb_sync_log.py --log '<run dir>/logs/train.a*.log' \
        --project harnessaudit --name qwen3.5-4b-outcome-only --state <run dir>/wandb_sync.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time
from pathlib import Path

STEP_RE = re.compile(r"\bstep:(\d+) - (.*)$")


def parse(line: str):
    m = STEP_RE.search(line)
    if not m:
        return None
    step = int(m.group(1))
    metrics = {}
    for part in m.group(2).split(" - "):
        key, sep, val = part.strip().rpartition(":")
        if not sep or not key:
            continue
        try:
            metrics[key] = float(val)
        except ValueError:
            pass
    return step, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True, help="glob of train log files")
    ap.add_argument("--project", default="harnessaudit")
    ap.add_argument("--entity", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--config", default=None, help="optional JSON file logged as run config")
    args = ap.parse_args()

    import wandb

    state_p = Path(args.state)
    state = json.loads(state_p.read_text()) if state_p.exists() else {}
    run_id = state.get("run_id") or wandb.util.generate_id()
    done = set(state.get("steps", []))
    config = json.loads(Path(args.config).read_text()) if args.config else None
    run = wandb.init(project=args.project, entity=args.entity, name=args.name, id=run_id,
                     resume="allow", config=config)
    print(f"wandb run: {run.url}", flush=True)

    def save():
        state_p.write_text(json.dumps({"run_id": run_id, "url": run.url, "steps": sorted(done)}))

    save()
    while True:
        pending = {}
        for f in sorted(glob.glob(args.log)):
            with open(f, errors="replace") as fh:
                for line in fh:
                    p = parse(line)
                    if p and p[0] not in done and p[1]:
                        pending[p[0]] = p[1]
        for step in sorted(pending):
            run.log(pending[step], step=step)
            done.add(step)
            print(f"{time.strftime('%F %T')} logged step {step} ({len(pending[step])} metrics)", flush=True)
        if pending:
            save()
        if os.path.exists(str(state_p) + ".stop"):
            break
        time.sleep(args.poll)
    run.finish()


if __name__ == "__main__":
    main()
