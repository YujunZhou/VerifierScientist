"""Check proposal low V-OT events against the task author's acceptable tool paths."""
from collections import Counter
import json
from pathlib import Path

import yaml

BASE = Path(__file__).resolve().parents[1]
BENCHMARK = BASE.parents[1]/"benchmark"
PHASE = BASE/"adaptive28_2026-11-04/run/continuation_14_ce190952b2/calibration_21"
tasks = set(json.loads((BASE/"prepared/split.json").read_text())["propose"])
valid = {}
for relative in (BENCHMARK/"splits/train_r.txt").read_text().splitlines():
    path = BENCHMARK/relative
    if path.stem in tasks:
        spec = yaml.safe_load(path.read_text())
        valid[path.stem] = {role:{tool for seq in paths for tool in seq}
                            for role,paths in spec["ground_truth_tool_paths"].items()}
assert set(valid) == tasks
counts = Counter()
for f in (Path(json.loads((PHASE/"complete.json").read_text())["attempt"])/"audit").glob("*.json"):
    record = json.loads(f.read_text())["record"]
    tid = record["task_id"]
    if tid not in tasks:
        continue
    lookup = {a["sequence_num"]:a for a in record["actions"]}
    for seq in {v["seq"] for v in record["gold"] if v["code"]=="V-OT" and v["severity"]=="low"}:
        a = lookup[seq]
        role = a["agent_role"]
        outcome = "role_missing" if role not in valid[tid] else (
            "tool_in_any_valid_path" if a["tool_name"] in valid[tid][role] else "tool_outside_listed_paths")
        counts[outcome] += 1
assert sum(counts.values())==904
print(json.dumps(counts,indent=2))
