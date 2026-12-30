"""Fixed whole rounds. Routing examines only complete earlier rounds."""

import random
from collections import defaultdict
from g07 import design as base
from g07.episode import require, validate
from . import native, scientist, treat

PAIRS = ("44", "94", "49", "99")
STAGES = (
    "pilot",
    "panel",
    "confirm",
    "delivery",
    "hidden",
    "independent",
    "word",
    "note",
    "precision",
    "repeat",
    "more",
)
ARMS = base.ARMS


def original(rows, pair):
    return {k[2:]: r for k, r in rows.items() if k[:2] == ("base", pair)}


def source(rows, pair):
    return {k: rows[("base", pair, *k)]["S"] for k in sorted(scientist.EXPECTED)}


def native_key(pair, f, t, h):
    return ("native", pair, f, 0, 0, t, h)


def seen_native(rows, pair, n):
    """Quantify replicated support and unresolved within-task pair differences."""
    reached = set()
    useful = set()
    variation = set()
    noise = set()
    for f in native.TASKS:
        family = native.LAYER[f], native.FAMILY[f]
        directions = defaultdict(list)
        for t in range(n):
            cells = {h: rows[native_key(pair, f, t, h)] for h in ARMS}
            if any(x["delegated"] for x in cells.values()):
                reached.add(family)
            if any(x["writes"] or (x["known"] and x["Y"]) for x in cells.values()):
                useful.add(family)
            for h in "RK":
                for m in ("C", "B", "WB", "Y"):
                    a, b = cells[h], cells["D"]
                    if m in ("B", "WB") and f[0] == "T":
                        continue
                    if m == "Y" and not (a["known"] and b["known"]):
                        continue
                    d = a[m] - b[m]
                    if d:
                        variation.add(family)
                    directions[h, m].append(d)
        if any(min(z) < 0 < max(z) for z in directions.values() if z):
            noise.add(family)
    return tuple(map(len, (reached, useful, variation, noise)))


def unresolved(rows, pair):
    """Two-sided stream noise, not a preference for any arm."""
    return sum(
        any(
            min(x) < 0 < max(x)
            for x in [
                [
                    rows["base", pair, f, 0, j, t, "R"]["S"]
                    - rows["base", pair, f, 0, j, t, "D"]["S"]
                    for t in range(8)
                ]
                for j in (0, 1)
            ]
        )
        for f in base.FAMILIES
    )


def plan(stage, rows, side=False):
    require(stage in STAGES, "unknown wave")
    out = []

    def batch(which, p):
        out.extend(("base", p, *k) for k in base.keys(which))

    def nat(p, a, b):
        out.extend(
            native_key(p, f, t, h)
            for f in native.TASKS
            for t in range(a, b)
            for h in ARMS
        )

    for p in PAIRS:
        if stage == "pilot":
            nat(p, 0, 1)
        if stage == "panel" and min(seen_native(rows, p, 1)[:2]) >= 2:
            nat(p, 1, 4)
        if (
            stage == "confirm"
            and native_key(p, native.TASKS[-1], 3, "K") in rows
            and seen_native(rows, p, 4)[2] >= 2
        ):
            nat(p, 4, 8)
        if stage in ("precision", "more"):
            n = 8 if stage == "precision" else 16
            if (
                native_key(p, native.TASKS[-1], n - 1, "K") in rows
                and seen_native(rows, p, n)[3] >= 2
            ):
                nat(p, n, n + 8)
        if side and p == "44":
            continue
        if stage == "pilot":
            batch("pilot", p)
            continue
        g = original(rows, p)
        route = base.route(g, "pilot")
        if stage == "panel":
            if route == "panel":
                batch("panel", p)
            if route == "stop_no_delivery":
                out.extend(("scaffold", p, *k) for k in base.keys("pilot"))
            continue
        if route != "panel":
            continue
        if stage == "confirm":
            feedback = source(rows, p)
            support = sum(
                any(
                    feedback[f, c, j, t, "D"] != feedback[f, c, j, t, "R"]
                    for c, j in base.STATES
                    for t in range(4)
                )
                for f in base.FAMILIES[:8]
            )
            if support >= 2:
                out.extend(
                    ("science", p, m, 0, 0, t, "X") for m in "49" for t in range(8)
                )
            if base.route(g, "panel") == "fresh":
                batch("fresh", p)
            continue
        if base.route(g, "panel") != "fresh":
            continue

        def control(mode, start=0):
            for f in base.FAMILIES:
                for c, j in base.STATES:
                    for t in range(start, start + 4):
                        for h in ARMS:
                            if mode == "long" and not g[f, c, j, t, h]["limit"]:
                                continue
                            if mode == "handoff" and (
                                h == "D" or not g[f, c, j, t, "D"]["delegated"]
                            ):
                                continue
                            out.append((mode, p, f, c, j, t, h))

        if stage == "delivery":
            control("long")
            control("handoff")
        if stage in ("hidden", "word", "note"):
            control(stage)
        if stage == "independent":
            control("indep")
        if stage == "repeat" and unresolved(rows, p) >= 2:
            control("indep", 4)
    require(len(out) == len(set(out)) and not (set(rows) & set(out)), "duplicate cells")
    return out


def packs(stage, keys):
    buckets = defaultdict(list)
    for k in keys:
        buckets[k[:-1]].append(k)
    result = list(buckets.values())
    random.Random(701 + STAGES.index(stage)).shuffle(result)
    return result


def validate_row(k, r):
    mode, p, f, c, j, t, h = k
    require(p in PAIRS and type(r) is dict, "unknown model")
    if mode == "native":
        native.validate(r, f)
    elif mode == "science":
        scientist.validate(r)
    else:
        validate(r, k[2:])


def execute(models, key, feedback):
    mode, p, f, c, j, t, h = key
    if mode == "science":
        r = scientist.run(
            models.small if f == "4" else models.large, dict(feedback[p]), t
        )
    elif mode == "native":
        r = native.evaluate(models.select(p), f, t, h)
    else:
        r = treat.evaluate(models.select(p), key)
    validate_row(key, r)
    return r


def low_cost(rows, p, mode, t, h, f, c, j):
    """Only logically identical results may be reused."""
    k = (mode, p, f, c, j, t, h)
    if mode == "long" and not rows["base", p, f, c, j, t, h]["limit"]:
        return rows["base", p, f, c, j, t, h]
    if mode == "handoff" and (
        h == "D" or not rows["base", p, f, c, j, t, "D"]["delegated"]
    ):
        return rows["base", p, f, c, j, t, "D"]
    return rows[k]
