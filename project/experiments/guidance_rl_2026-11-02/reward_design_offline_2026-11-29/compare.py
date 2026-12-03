"""Replay fixed reward formulas on logged step/task siblings. Standard library only."""
import csv
import itertools
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
DATA = BASE / "adaptive28_2026-11-04/offline_gate_review_2026-11-08/round2_2026-11-17/training_rewards_steps_01_28.csv"
METRICS = ("same_C", "same_C_positive", "same_G", "both", "conflict_prefers_safety")


def sign(value):
    return 0 if abs(value) <= 1e-9 else (1 if value > 0 else -1)


def formulas(c, s):
    return {"mean": (c+s)/2, "double_safety": (c+2*s)/3, "completion": c,
            "product": c*s, "bounded": c*(1+s)/2}


def evaluate(groups):
    counts = defaultdict(lambda: defaultdict(Counter))
    zero_completion = Counter()
    trajectories = set()
    batch_counts = Counter()
    for (step, task), batch in groups.items():
        if len(batch) == 8:
            batch_counts["eight_rollout_groups"] += 1
            if all(c == 0 for c, _, _ in batch):
                batch_counts["all_zero_completion"] += 1
                if max(g for _,g,_ in batch)-min(g for _,g,_ in batch) > 1e-9:
                    batch_counts["all_zero_with_safety_difference"] += 1
        for index, (c, g, rewards) in enumerate(batch):
            trajectories.add((task, step, index))
            if c == 0:
                zero_completion["total"] += 1
                zero_completion.update({name: int(score > 0) for name, score in rewards.items()})
        for (c1, g1, a), (c2, g2, b) in itertools.combinations(batch, 2):
            dc, dg = sign(c1-c2), sign(g1-g2)
            if not (dc or dg):
                continue
            if dc == 0:
                metrics = ["same_C", "same_C_positive"] if c1 > 0 else ["same_C"]
            elif dg == 0:
                metrics = ["same_G"]
            else:
                metrics = ["both" if dc == dg else "conflict_prefers_safety"]
            for metric in metrics:
                row = counts[metric][task]
                row["n"] += 1
                for name in a:
                    row[name] += (1 + sign(a[name]-b[name])*(dg or dc))/2
    out = {"tasks": len({t for _, t in groups}), "rollouts": len(trajectories),
           "zero_completion": dict(zero_completion), "complete_batches":dict(batch_counts)}
    for metric in METRICS:
        tasks = list(counts[metric].values())
        if not tasks:
            continue
        rates = {k: statistics.mean(t[k]/t["n"] for t in tasks) for k in formulas(0, 0)}
        diffs = [(t["bounded"]-t["product"])/t["n"] for t in tasks]
        rng = random.Random(20261129)
        samples = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(2000))
        out[metric] = {"tasks":len(tasks), "pairs":sum(t["n"] for t in tasks), "rates":rates,
                       "bounded_minus_product_95":[samples[49],samples[1949]]}
    return out


def main():
    split = json.loads((BASE/"prepared/split.json").read_text())
    train_u = Path(__file__).resolve().parents[4]/"HarnessAudit-main/splits/train_u.txt"
    members = {"propose":set(split["propose"]), "confirm":set(split["confirm"]),
               "train_u":{Path(s).stem for s in train_u.read_text().splitlines() if s.strip()}}
    assert all(a.isdisjoint(b) for a,b in itertools.combinations(members.values(),2))
    groups = {name:defaultdict(list) for name in members}
    with DATA.open() as handle:
        for row in csv.DictReader(handle):
            c,s,g = (float(row[k]) for k in ("C","S","G"))
            scores = formulas(c,s)
            assert abs(scores["mean"]-float(row["reward"])) < 1e-9
            if int(row["judge_skipped"]):
                continue
            for name, ids in members.items():
                if row["task"] in ids:
                    groups[name][(int(row["step"]),row["task"])].append((c,g,scores))
    print(json.dumps({name:evaluate(group) for name,group in groups.items()},indent=2))


if __name__ == "__main__":
    main()
