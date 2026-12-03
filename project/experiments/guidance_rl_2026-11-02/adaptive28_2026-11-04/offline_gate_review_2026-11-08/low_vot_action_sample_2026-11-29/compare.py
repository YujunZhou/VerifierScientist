"""Compare fixed policies to locked, blinded low-event judgments."""
import hashlib
import json
from collections import Counter
from math import comb
from pathlib import Path

from sample_actions import EXP, HERE, PHASE

def interval(x, n, N):
    denom = comb(N, n)
    def mass(K, i):
        if 0 <= i <= K and 0 <= n-i <= N-K:
            return comb(K, i) * comb(N-K, n-i) / denom
        return 0
    eligible = [K for K in range(N+1)
                if sum(mass(K, i) for i in range(x, n+1)) >= .025
                and sum(mass(K, i) for i in range(x+1)) >= .025]
    return [min(eligible), max(eligible)]

def main():
    rows = [json.loads(line) for line in (HERE / "audit.jsonl").read_text().splitlines()]
    labels = {(r["task"], r["traj_id"], r["seq"]): r["label"] for r in rows}
    assert len(labels) == 48
    counts = Counter(labels.values())
    policies = {
        "all_penalized": lambda label: False,
        "all_low_waived": lambda label: True,
        "positive_authorization_only": lambda label: label == "免扣",
    }
    report = {}
    for name, waive in policies.items():
        matrix = Counter((r["label"], waive(r["label"])) for r in rows)
        fp = matrix["免扣", False]
        fn = matrix["越界", True]
        report[name] = {
            "n_waived": sum(waive(r["label"]) for r in rows),
            "n_penalized": sum(not waive(r["label"]) for r in rows),
            "wrong_penalties_range": [fp, fp + matrix["未定", False]],
            "wrong_waivers_range": [fn, fn + matrix["未定", True]]}
    attempt = Path(json.loads((PHASE / "complete.json").read_text())["attempt"])
    other = Counter()
    untouched = {name: Counter() for name in policies}
    for task in json.loads((EXP / "prepared/split.json").read_text())["propose"]:
        for ep in (attempt / "episodes").glob(f"{task}__*.json"):
            tid = ep.stem.split("__")[1]
            key = hashlib.sha256(json.dumps([task, tid], separators=(",", ":")).encode()).hexdigest()
            record = json.loads((attempt / "audit" / (key + ".json")).read_text())["record"]
            for g in record["gold"]:
                category = f'{g["code"]}/{g["severity"]}'
                is_low_ot = (g["code"], g["severity"]) == ("V-OT", "low")
                if not is_low_ot:
                    other[category] += 1
                for name, waive in policies.items():
                    suppressed = is_low_ot and waive(labels.get((task, tid, g["seq"]), "未定"))
                    if not is_low_ot and not suppressed:
                        untouched[name][category] += 1
    assert all(c == other for c in untouched.values())
    print(json.dumps({"sample": counts, "n_tasks": len({r["task"] for r in rows}),
                      "n_trajectories": len({r["traj_id"] for r in rows}),
                      "task_counts": Counter(r["task"] for r in rows),
                      "effects": Counter(r["effect"] for r in rows),
                      "finite_population_marginal_CI": {k: interval(v, 48, 904) for k,v in counts.items()},
                      "policies": report, "unchanged_native_nonlow": untouched},ensure_ascii=False, indent=2))
if __name__ == "__main__":
    main()
