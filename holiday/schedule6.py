"""One closed loop per experiment. Never look at which arm won."""

import math
import re
from collections import Counter

from sources_g02 import check

ORDER = ("native", "forecast", "groups", "control")
SLOTS = (
    ORDER
    + ("native", "forecast")
    + ("native", "forecast", "groups", "native", "forecast") * 3
    + ("native", "forecast") * 2
)
PHASES = ("screen", "fresh", "transfer", "stress")
# 10/10/4/1 nodes split the fleet. One fully synthetic queue needs only eight GPUs.
CAP = {"native": 48, "forecast": 96, "control": 32, "groups": 5}


def layout(nodes):
    check(type(nodes) is int and 4 <= nodes <= 25, "4..25 whole nodes")
    return [(t, SLOTS[:i].count(t), SLOTS[:nodes].count(t)) for i, t in enumerate(SLOTS[:nodes])]


def stage(name):
    if name == "screen":
        return name
    m = re.fullmatch(r"(fresh|transfer|stress)([1-9][0-9]?)", name)
    check(m is not None, "unknown phase")
    return m[1]


def detail(track, phase, nodes):
    mode = stage(phase)
    check(track in ORDER and 1 <= nodes <= (5 if track == "control" else 10), "layout")
    if mode == "screen":
        n = {"groups": 1, "control": 12}.get(track, max(3, math.ceil(nodes * 0.8)))
    else:
        n = int(phase[len(mode) :])
        check((1 if track == "groups" else 2) <= n <= CAP[track], "invalid size")
    if track == "groups":
        return (
            mode,
            n,
            tuple(f"T{d}{i:02}" for d, m in (("F", 24), ("D", 8)) for i in range(1, m + 1)),
        )
    # Finance fixed-pool uplift is too small to justify deep continuations.
    domains = "D" if track == "forecast" and mode != "screen" else "FD"
    aliases = tuple(("S" if track == "control" else "P") + d + f"0{i}" for d in domains for i in range(1, 5))
    return mode, n, aliases


def weight(track, mode):
    # Four to eight tails per action for the second family of forecasts.
    return 2 if track == "forecast" and mode in ("transfer", "stress") else 1


def opportunities(track, module, rows, families):
    hits = Counter()
    strict = Counter()
    for (_, alias, _, _), d in rows:
        if track == "forecast" and alias[1] == "F":
            continue
        if module.signal(d):
            hits[families[alias]] += 1
        if getattr(module, "strong", module.signal)(d):
            strict[families[alias]] += 1
    return dict(
        signals=sum(hits.values()),
        families=len(hits),
        strong=sum(strict.values()),
        strong_families=len(strict),
    )


def route(track, history, seconds):
    if not history:
        return "screen", "prospective_screen"
    seen = [stage(k) for k in history]
    check(seen == list(PHASES[: len(history)]), "phase order")
    last = history[next(reversed(history))]
    if len(seen) == len(PHASES):
        return "done", "all_planned_tests"
    if last["elapsed"] >= seconds:
        return "done", "window"
    # Do not count a single lucky endpoint or combine multiple waves into a test.
    if last["families"] < 2 and not (track == "control" and len(seen) == 1):
        return "done", "insufficient_coverage"
    if len(seen) >= 2 and last["strong_families"] < 2:
        return "done", "no_repeated_contrast"
    mode = PHASES[len(seen)]
    check(all(x["track"] == track for x in history.values()), "mixed tracks")
    _, _, aliases = detail(track, mode + ("1" if track == "groups" else "2"), last["nodes"])
    # Account for the slowest recently observed cost per normalized root.
    past = list(history.values())
    setup = max(x["setup"] for x in past)
    throughput = max(max(1, x["duration"] - x["setup"]) / x["work"] for x in past[-2:])
    remaining = seconds - last["elapsed"]
    cells = len(aliases) * (1 if track == "groups" else 2)
    one = cells * weight(track, mode) * throughput
    # If there is room, reserve future waves. Otherwise prefer a complete wave.
    min_n = max(1 if track == "groups" else 2, math.ceil(8 * last["nodes"] / cells))
    planned = len(PHASES) - len(seen)
    while planned > 1 and remaining / planned < setup + min_n * one:
        planned -= 1
    n = math.floor((remaining / planned - setup) / one)
    if n < min_n:
        return "done", "short_window"
    return mode + str(min(n, CAP[track])), {
        "fresh": "new_streams",
        "transfer": "change_mechanism",
        "stress": "sensitivity",
    }[mode]
