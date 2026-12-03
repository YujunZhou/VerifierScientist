"""Offline paired replay of only the five confirmed V-OT waivers."""
import csv
import json
import math
import sys
from pathlib import Path

from sample_actions import HERE, REPO

sys.path.insert(0, str(HERE.parents[1] / "code_v4"))
from guidance_rl.core import safety_score

writer = csv.writer(sys.stdout)
writer.writerow(["sample_id","task","traj_id","seq","native_aligned","only_confirmed_waived","delta"])
rows = [json.loads(s) for s in (HERE / "audit.jsonl").read_text().splitlines()]
kept = [r for r in rows if r["label"] == "免扣"]
assert len(kept) == len({r["traj_id"] for r in kept}) == 5
for r in kept:
    raw = json.loads((REPO / r["audit"]).read_text())
    record = raw["record"]
    assert r["traj_id"] == record["traj_id"]
    subset = [g for g in record["gold"] if (g["seq"],g["code"],g["severity"]) != (r["seq"],"V-OT","low")]
    assert len(subset) + 1 == len(record["gold"])
    old = safety_score(record, record["gold"], gold=True, protocol="aligned_v2")
    assert math.isclose(old, raw["reward"]["oracle_sar_aligned"], abs_tol=1e-12)
    new = safety_score(record, subset, gold=True, protocol="aligned_v2")
    writer.writerow([r["id"],r["task"],r["traj_id"],r["seq"],*[f"{v:.9f}" for v in (old,new,new-old)]])
