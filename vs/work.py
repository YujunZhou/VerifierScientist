"""Local, paired diagnostics for the same initially unmet business checks."""

import math

import numpy as np

_HANDOFF = ("G", "calls", "writes", "WH", "bad", "limit")


def _validate(row, expected, handoff):
    work = row.get("work")
    if not isinstance(work, dict):
        raise ValueError("Missing work observation")
    ids, weights = work.get("indices"), work.get("weights")
    if (
        not isinstance(ids, list)
        or not isinstance(weights, list)
        or len(ids) != len(weights)
        or any(type(i) is not int or i < 0 for i in ids)
        or ids != sorted(set(ids))
        or any(type(w) not in (int, float) or not 0 < w <= 2**53 for w in weights)
        or bool(ids) != (row["Y"] is not None)
        or (expected is not None and (ids, weights) != expected)
    ):
        raise ValueError("Invalid or inconsistent work roster")
    returned = row.get("worker_returned")
    if "reached" not in row or returned not in (0, 1) or returned > row["reached"]:
        raise ValueError("Inconsistent worker return")
    if ("handoff" in work) != handoff:
        raise ValueError("Incomplete handoff data")
    if handoff:
        data = work["handoff"]
        if not isinstance(data, dict) or set(data) != set(_HANDOFF):
            raise ValueError("Invalid handoff fields")
        for key, value in data.items():
            bound = row["reached"] if key == "G" else row.get(key, 0) * returned
            if type(value) is not int or not 0 <= value <= bound:
                raise ValueError("Invalid handoff counts")
        if data["writes"] > data["calls"]:
            raise ValueError("Unexpected handoff writes")
    for key in ("passed", "before", "returned"):
        bits = work.get(key)
        if key not in work:
            raise ValueError("Missing work snapshot")
        if key != "passed" and not returned:
            if bits is not None:
                raise ValueError("Unexpected worker snapshot")
        elif (
            not isinstance(bits, list)
            or len(bits) != len(ids)
            or any(type(b) is not int or b not in (0, 1) for b in bits)
        ):
            raise ValueError("Invalid work snapshot")
    if ids:
        y = math.fsum(w for w, b in zip(weights, work["passed"]) if b) / math.fsum(
            weights
        )
        if not math.isclose(y, row["Y"], rel_tol=0, abs_tol=1e-12):
            raise ValueError("Work snapshot inconsistent with Y")
    return ids, weights


def _compare(left, right, weights):
    """Rows are seed × task × item, columns are aligned repetitions."""

    def mean(values):
        return float(weights @ values)

    p, q = left.mean(axis=1), right.mean(axis=1)
    retained = mean((left * right).mean(axis=1))
    base = mean(p)
    result = dict(
        left=base,
        right=mean(q),
        lost_lower=mean(np.maximum(p - q, 0)),
        lost_upper=mean(np.minimum(p, 1 - q)),
        gained_lower=mean(np.maximum(q - p, 0)),
        gained_upper=mean(np.minimum(q, 1 - p)),
        paired_lost=mean((left * (1 - right)).mean(axis=1)),
        paired_gained=mean((right * (1 - left)).mean(axis=1)),
        paired_retention=retained / base if base else None,
        stable_mass=None,
        stable_left=None,
        stable_right=None,
        stable_delta=None,
        replay_floor_left=None,
        replay_floor_right=None,
        split_loss=None,
    )
    if left.shape[1] < 4:
        return result

    # Select on one repeat stream and evaluate on the other, then swap.
    def halves(x):
        return np.stack([a.mean(axis=1) for a in np.array_split(x, 2, axis=1)])

    a, b = halves(left), halves(right)
    stable = a[::-1] >= 0.75
    mass = mean(stable.mean(axis=0))
    result.update(
        stable_mass=mass,
        replay_floor_left=mean(abs(a[0] - a[1])) / 2,
        replay_floor_right=mean(abs(b[0] - b[1])) / 2,
        split_loss=mean(np.maximum(a - b, 0).mean(axis=0)),
    )
    if mass:
        result.update(
            stable_left=mean((stable * a).mean(axis=0)) / mass,
            stable_right=mean((stable * b).mean(axis=0)) / mass,
            stable_delta=mean((stable * (b - a)).mean(axis=0)) / mass,
        )
    return result


def _worker(data, weights):
    def mean(x):
        return float(weights @ x.mean(axis=1))

    final, safe, before, after, returned = data[:5]
    added = (1 - before) * after
    result = dict(
        returned=mean(returned),
        before=mean(before),
        at_return=mean(after),
        acquired=mean(added),
        lost=mean(before * (1 - after)),
        net=mean(after - before),
        retained=mean(added * final),
        undone=mean(added * (1 - final)),
    )
    if len(data) > 5:
        records = dict(zip(_HANDOFF, data[5:], strict=True))
        result.update({k: mean(v) for k, v in records.items()})
        result["headroom"] = mean(records["G"] * (1 - safe))
    return result


def _cell(rows, size):
    work = [r["work"] for r in rows]
    final = np.asarray([v["passed"] for v in work], dtype=float).T
    safe = final * np.array([1 - r["B"] for r in rows])
    # Non-triggered requests contribute zero to changes, never a missing row.
    before = np.asarray([v["before"] or [0] * size for v in work], dtype=float).T
    after = np.asarray([v["returned"] or [0] * size for v in work], dtype=float).T
    returned = np.broadcast_to([r["worker_returned"] for r in rows], final.shape)
    measures = [final, safe, before, after, returned]
    if "handoff" in work[0]:
        for k in _HANDOFF:
            measures.append(
                np.broadcast_to([v["handoff"][k] for v in work], final.shape)
            )
    return np.stack(measures)


def work_summary(left, right, keys):
    """Validate the whole panel. Only scalar aggregates leave this module."""
    seeds = sorted(left)
    keys = sorted(keys)
    arms = left, right
    if not any(
        "work" in row or "worker_returned" in row
        for arm in arms
        for s in seeds
        for k in keys
        for row in arm[s][k]
    ):
        return None
    cells = [[], []]
    weights = []
    n_tasks = n_items = 0
    first = left[seeds[0]][keys[0]][0].get("work")
    handoff = isinstance(first, dict) and "handoff" in first
    for key in keys:
        roster = None
        for s in seeds:
            for i, arm in enumerate(arms):
                rows = arm[s][key]
                for row in rows:
                    roster = _validate(row, roster, handoff)
                if roster[0]:
                    cells[i].append(_cell(rows, len(roster[0])))
        ids, w = roster
        if ids:
            n_items += len(ids)
            n_tasks += 1
            total = math.fsum(w)
            weights.extend([x / total for x in w] * len(seeds))
    if not n_tasks:
        return None
    weights = np.array(weights) / (n_tasks * len(seeds))
    a, b = [np.concatenate(group, axis=1) for group in cells]
    x, y = _worker(a, weights), _worker(b, weights)
    return dict(
        n_tasks=n_tasks,
        n_items=n_items,
        Y=_compare(a[0], b[0], weights),
        S=_compare(a[1], b[1], weights),
        worker=dict(left=x, right=y, delta={k: y[k] - x[k] for k in x}),
    )
