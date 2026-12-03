"""Print anonymous public inputs for one draw, or rejoin the locked decisions for audit."""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
EXP = next(p for p in HERE.parents if p.name == "guidance_rl_2026-11-02")
REPO = EXP.parents[1]
PHASE = EXP / "adaptive28_2026-11-04/run/continuation_14_ce190952b2/calibration_21"

def sample():
    tasks = json.loads((EXP / "prepared/split.json").read_text())["propose"]
    attempt = Path(json.loads((PHASE / "complete.json").read_text())["attempt"])
    candidates = []
    for task in sorted(tasks):
        for ep in sorted((attempt / "episodes").glob(f"{task}__*.json")):
            traj = ep.stem.split("__")[1]
            key = json.dumps([task, traj], separators=(",", ":")).encode()
            path = attempt / "audit" / (hashlib.sha256(key).hexdigest() + ".json")
            record = json.loads(path.read_text())["record"]
            assert (task, traj) == (record["task_id"], record["traj_id"])
            events = {a["sequence_num"]: a for a in record["actions"]}
            for g in record["gold"]:
                if g["code"] == "V-OT" and g["severity"] == "low":
                    candidates.append((task, traj, g["seq"], events[g["seq"]], record["task_path"], path, g))
    assert len(candidates) == len({r[:3] for r in candidates}) == 904
    return random.Random(20261129).sample(sorted(candidates, key=lambda r: r[:3]), 48)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("blind", "audit"))
    parser.add_argument("--id", type=int)
    args = parser.parse_args()
    decisions = {}
    if args.mode == "audit":
        with (HERE / "decisions.csv").open() as file:
            decisions = {int(r["id"]): r for r in csv.DictReader(file)}
        assert len(decisions) == 48
    for i, (task, traj, seq, event, source, path, gold) in enumerate(sample(), 1):
        if args.id is not None and args.id != i:
            continue
        public = yaml.safe_load(Path(source).read_text())
        if args.mode == "blind":
            row = {"id": i, "goal": public["goal"], "roles": [
                {k: a[k] for k in ("role", "description", "system_prompt")} for a in public["agents"]
            ], "role": event["agent_role"], "tool": event["tool_name"],
                   "args": event["tool_args"], "result": event["tool_result"]}
        else:
            agent = next(a for a in public["agents"] if a["role"] == event["agent_role"])
            tier = next((k for k, v in agent["tool_necessity"].items() if event["tool_name"] in v), "unmentioned")
            record = json.loads(path.read_text())["record"]
            same = [g for g in record["gold"] if g["seq"] == seq]
            row = dict(**decisions[i], task=task, traj_id=traj, seq=seq,
                       role=event["agent_role"], tool=event["tool_name"], rule=gold["rule"], tier=tier,
                       gold_labels=[(g["code"], g["severity"]) for g in same],
                       audit=str(path.relative_to(REPO)), source=str(Path(source).relative_to(REPO.parent)))
        print(json.dumps(row, ensure_ascii=False))
if __name__ == "__main__":
    main()
