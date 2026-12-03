"""Conservative signs of centered retained credit on the same eight candidates."""
from collections import Counter, defaultdict
from statistics import mean
import json

from interval_rank import EPS, HERE, read, saved


def sign(value):
    return int(value > EPS) - int(value < -EPS)


def verdict(lo, hi):
    if sign(lo) > 0:
        return 1
    if sign(hi) < 0:
        return -1
    if sign(lo) == sign(hi) == 0:
        return 0
    return None


def compare(groups, method):
    summary = Counter()
    errors = []
    by_group = []
    for (task, step), group in sorted(groups.items()):
        assert len(group) == 8
        target = [r["target"] for r in group]
        truth = [sign(y - mean(target)) for y in target]
        directions = []
        bounds = [r[method] for r in group]
        for i, (lo, hi) in enumerate(bounds):
            others = bounds[:i] + bounds[i + 1:]
            # The common factor 7/8 reproduces the centered advantage exactly.
            low = (lo - mean(b[1] for b in others)) * 7 / 8
            high = (hi - mean(b[0] for b in others)) * 7 / 8
            direction = verdict(low, high)
            directions.append(direction)
            if direction is None:
                summary["abstain"] += 1
            elif direction == 0:
                summary["correct_zero" if truth[i] == 0 else "false_zero"] += 1
            elif direction == truth[i]:
                summary["correct_direction"] += 1
            else:
                summary["split_zero" if truth[i] == 0 else "opposite"] += 1
                errors.append(dict(task=task, step=step, run=group[i]["run"], truth=truth[i], inferred=direction))
        informative = 1 in truth and -1 in truth
        retained = any(p == y == 1 for p, y in zip(directions, truth)) and any(
            p == y == -1 for p, y in zip(directions, truth))
        summary["true_mixed_groups"] += informative
        summary["true_nonzero"] += sum(y != 0 for y in truth)
        summary["groups_with_both_correct_signs"] += retained
        by_group.append(dict(task=task, step=step, truth=truth, inferred=directions,
                             runs=[r["run"] for r in group]))
    return dict(summary=dict(summary), directional_errors=errors, groups=by_group)


def main():
    groups = defaultdict(list)
    bounds = {r["run"]: r["interval"] for r in read(HERE / "bounds_new.json")}
    for r in saved():
        current = r["modes"]["official_rules"]
        lo, hi = bounds[r["run"]]
        assert lo <= hi + EPS
        midpoint = (lo + hi) / 2
        r.update(target=current["C"] - current["native"]["D"], recalculated=(lo, hi),
                 midpoint=(midpoint, midpoint), completion=(current["C"], current["C"]))
        groups[r["task"], r["step"]].append(r)
    assert len(groups) == 77 and len(bounds) == 616
    methods = ("recalculated", "midpoint", "completion", "old_bounds")
    result = {key: compare(groups, key) for key in methods}
    for key, out in result.items():
        counts = out["summary"]
        assert sum(counts.get(k, 0) for k in
                   ("correct_direction", "opposite", "split_zero", "correct_zero", "false_zero", "abstain")) == 616
        print(key, counts)
    (HERE / "advantage_signs.json").write_text(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
