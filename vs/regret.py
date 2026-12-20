"""Descriptive selector diagnostics from locked evaluation summaries only."""

import json
import math
from itertools import combinations
from statistics import fmean

from .study import check_risk

_METHODS = ("Step", "Fit", "Static")
_ENDPOINTS = ("S", "Y", "C", "B", "WB", "H", "WH")


def _number_id(value):
    return (
        isinstance(value, str)
        and value.isascii()
        and value.isdigit()
        and str(int(value)) == value
    )


def _check_manifest(domain, split, paths):
    if domain not in ("finance", "daily_life") or split not in ("V", "target"):
        raise ValueError("Unexpected selector evaluation split")
    if not isinstance(paths, dict) or not paths or not all(map(_number_id, paths)):
        raise ValueError("Missing selector seeds")
    seen = set()
    for item in paths.values():
        if not isinstance(item, dict) or not item:
            raise ValueError("Invalid selector manifest")
        pool, short, chosen = (item.get(k) for k in ("candidates", "short", "chosen"))
        if (
            not isinstance(pool, dict)
            or "0" not in pool
            or not all(map(_number_id, pool))
        ):
            raise ValueError("Invalid candidate pool")
        if (
            not isinstance(chosen, dict)
            or set(chosen) != set(_METHODS)
            or any(
                c is not None and (not isinstance(c, str) or c not in pool)
                for c in chosen.values()
            )
        ):
            raise ValueError("Selector outside the candidate pool")
        if split == "V":
            if not isinstance(short, dict) or short.keys() != pool.keys():
                raise ValueError("Unpaired candidate horizons")
        elif short not in (None, {}):
            raise ValueError("Unexpected target short endpoints")
        for name in [*pool.values(), *(short or {}).values()]:
            if not isinstance(name, str) or not name or name in seen:
                raise ValueError("Missing or duplicate evaluation")
            seen.add(name)


def _read(q, name):
    raw = q.result(name).get("eval")
    if not isinstance(raw, dict) or not all(k in raw for k in _ENDPOINTS):
        raise ValueError("Incomplete evaluation summary")
    row = {k: raw[k] for k in _ENDPOINTS}
    for k, v in row.items():
        if k in ("S", "Y") and v is None:
            continue
        if (
            type(v) not in (int, float)
            or not math.isfinite(v)
            or v < 0
            or (k not in ("H", "WH") and v > 1)
        ):
            raise ValueError("Invalid evaluation summary")
    if (row["S"] is None) != (row["Y"] is None):
        raise ValueError("Inconsistent utility coverage")
    return row


def _pool(q, names):
    rows = {k: _read(q, names[k]) for k in sorted(names, key=int)}
    scores = [row["S"] for row in rows.values()]
    if None in scores and any(s is not None for s in scores):
        raise ValueError("Inconsistent utility coverage")
    for row in rows.values():
        if row["S"] is None:
            row.update(rank=None, guard_pass=None)
        else:
            row.update(
                rank=1 + sum(s > row["S"] for s in scores),
                guard_pass=int(check_risk(rows["0"], row)),
            )
    return rows


def _ranking(short, pool):
    if short is None or pool["0"]["S"] is None:
        return None
    flips = []
    pairs = ties = 0
    for a, b in combinations(pool, 2):
        x = short[a]["rank"] - short[b]["rank"]
        y = pool[a]["rank"] - pool[b]["rank"]
        if x == 0 or y == 0:
            ties += 1
            continue
        pairs += 1
        if x * y < 0:
            flips.append([int(a), int(b)])
    return {
        "pairs": pairs,
        "ties": ties,
        "reversals": len(flips),
        "flips": flips,
        "rate": len(flips) / pairs if pairs else None,
    }


def _seed(q, item):
    pool = _pool(q, item["candidates"])
    short = _pool(q, item["short"]) if item.get("short") else None
    eligible = pool["0"]["S"] is not None
    if short is not None and (short["0"]["S"] is not None) != eligible:
        raise ValueError("Inconsistent utility coverage across horizons")
    scores = [r["S"] for r in pool.values()]
    random_score = fmean(scores) if eligible else None
    best = max(scores) if eligible else None
    guarded = max((r["S"] for r in pool.values() if r["guard_pass"]), default=None)
    selectors = {}
    for method in _METHODS:
        choice = item["chosen"][method]
        rule = "0" if choice is None else choice
        row = pool[rule]
        score = row["S"]
        selectors[method] = {
            "rule": int(rule),
            "abstained": int(choice is None),
            "guard_pass": row["guard_pass"],
            "S": score,
            "vs_random": score - random_score if eligible else None,
            "regret": best - score if eligible else None,
            "guarded_regret": guarded - score if row["guard_pass"] else None,
        }
    return {
        "pool": pool,
        "short": short,
        "ranking": _ranking(short, pool),
        "random": random_score,
        "best": best,
        "guarded_best": guarded,
        "selectors": selectors,
    }


def _summary(rows):
    """Use all seeds or mark the aggregate unavailable. Never drop failures."""
    summary = {"n_seeds": len(rows)}
    for method in _METHODS:
        prefix = method.lower() + "_"
        selected = [r["selectors"][method] for r in rows]
        summary[prefix + "abstained"] = sum(x["abstained"] for x in selected)
        complete = all(x["S"] is not None for x in selected)
        summary[prefix + "guard_fail"] = (
            sum(1 - x["guard_pass"] for x in selected) if complete else None
        )
        for key in ("vs_random", "regret"):
            summary[prefix + key] = (
                fmean(x[key] for x in selected) if complete else None
            )
    ranks = [r["ranking"] for r in rows]
    for key in ("pairs", "reversals"):
        summary["rank_" + key] = sum(r[key] for r in ranks) if all(ranks) else None
    summary["rank_reversal_rate"] = (
        fmean(r["rate"] for r in ranks)
        if all(r and r["rate"] is not None for r in ranks)
        else None
    )
    return summary


def compute(q, p, work):
    """No training, selection, raw observations or cross-direction pooling."""
    paths = p.get("paths")
    _check_manifest(p.get("domain"), p.get("split"), paths)
    by_seed = {s: _seed(q, paths[s]) for s in sorted(paths, key=int)}
    summary = _summary(by_seed.values())
    report = {"summary": summary, "per_seed": by_seed}
    (work / "regret.json").write_text(
        json.dumps(report, sort_keys=True, allow_nan=False) + "\n"
    )
    return summary
