"""Fixed, fully crossed source pilot. No outcome-guided selection of families."""

from itertools import product
from .episode import require, STATES, ARMS
from .world import FAMILIES

FIRST = FAMILIES[:2]
BLOCKS = {"pilot": (FIRST, 0), "panel": (FAMILIES[2:], 0), "fresh": (FAMILIES, 4)}
FLAGS = (
    "manual",
    "post",
    "filtered",
    "D",
    "H",
    "WH",
    "checked",
    "auto",
    "extra",
    "delegated",
    "bad",
    "limit",
    "cut",
    "context",
)
TOTALS = (
    "manual",
    "post",
    "filtered",
    "H",
    "WH",
    "extra",
    "router",
    "worker",
    "input",
    "output",
    "cut",
    "context",
    "bad",
    "calls",
    "writes",
)


def keys(stage):
    fs, start = BLOCKS[stage]
    return [
        (f, c, a, t, h)
        for f, (c, a), t, h in product(fs, STATES, range(start, start + 4), ARMS)
    ]


def ready(rows, stage):
    require(all(k in rows for k in keys(stage)), "incomplete stage")


def route(rows, stage):
    ready(rows, "pilot")
    good = [
        sum(rows[k]["S"] for k in keys("pilot") if k[0] == f and k[-1] != "K")
        for f in FIRST
    ]
    if min(good) == 0:
        return "stop_no_delivery"
    if sum(good) == 96:
        return "stop_ceiling"
    if stage == "pilot" and FAMILIES[2:]:
        return "panel"
    ready(rows, "panel")
    different, automatic = exposure(rows)
    if min(different, automatic) < 2:
        return "stop_exposure"
    if stage != "fresh":
        return "fresh"
    ready(rows, "fresh")
    return "complete"


def exposure(rows):
    different = automatic = 0
    for f in FAMILIES:
        different += any(
            rows[f, 0, j, t, "D"]["S"] != rows[f, 0, j, t, "R"]["S"]
            for j, t in product(range(2), range(4))
        )
        automatic += any(rows[f, 0, 1, t, "D"]["auto"] > 0 for t in range(4))
    return different, automatic


def sequence(rows):
    stage, path, expected = "pilot", [], set()
    while stage in BLOCKS:
        path.append(stage)
        expected.update(keys(stage))
        stage = route(rows, stage)
    require(set(rows) == expected, "unexpected branch or duplicate")
    return path, stage


def policy(rows, f, start):
    """All signed differences are counts. No future outcomes enter the action rule."""
    scores = {k: 0 for k in "DMRKAU"}
    delta = [0] * 4
    gain = loss = uptake = 0
    for i, (c, j) in enumerate(STATES):
        for t in range(start, start + 4):
            r = {h: rows[f, c, j, t, h] for h in ARMS}
            y = {h: r[h]["S"] for h in ARMS}
            # A uses the predeclared condition. U keeps the decision from j=0.
            y["A"] = y["R"] if not (c or j) else y["D"]
            y["U"] = y["R"] if not c else y["D"]
            for h in scores:
                scores[h] += y[h]
            delta[i] += y["R"] - y["D"]
            if j:
                gain += int(y["A"] > y["U"])
                loss += int(y["A"] < y["U"])
            if not c:
                uptake += (2 * j - 1) * int(bool(r["D"]["checked"]))
    require(scores["A"] - scores["U"] == gain - loss == -delta[1], "paired mismatch")
    return (
        [scores[h] for h in "DMRKAU"]
        + delta
        + [delta[0] - delta[1], gain, loss, uptake]
    )


def families(rows):
    return [(f, t) for t in (0, 4) for f in FAMILIES if (f, 0, 0, t, "D") in rows]
