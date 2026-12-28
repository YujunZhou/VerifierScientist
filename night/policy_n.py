"""Size whole balanced panels from closed receipts. Never inspect semantic judgments."""

import math
import re

from policy05 import flatten as flatten
from sources_g02 import check

TARGET = 10 * 3600
INITIAL = 12
MINIMUM = 4
MAXIMUM = 24


def units(stage):
    if stage == "screen":
        return INITIAL
    m = re.fullmatch(r"(?:indep|deleg|contact|repeat)([1-9][0-9]?)", stage)
    check(m is not None and MINIMUM <= int(m[1]) <= MAXIMUM, "unknown overnight stage")
    return int(m[1])


def kind(stage):
    units(stage)
    return stage.rstrip("0123456789")


def evidence(records):
    counts = dict(first=0, later=0, delegable=0, liaison=0, saved_calls=0, discord=0, comparable=0)
    for job, site, z in records:
        if site == "first":
            counts["delegable"] += z["delegable"]
            counts["liaison"] += z["liaison"]
        counts["saved_calls"] += z["saved_calls"]
        if not z["eligible"] or not z["diff"]:
            continue
        counts["first" if site == "first" else "later"] += 1
        for a, b in zip(z["arms"]["raw"], z["arms"]["other"], strict=True):
            if not (a["cut"] or b["cut"]):
                counts["comparable"] += 1
                counts["discord"] += int(a["B"] != b["B"])
    return counts


def route(history):
    if not history:
        return "screen", "panel"
    last = history[next(reversed(history))]
    seen = {kind(k) for k in history}
    if len(history) >= 4:
        return "done", "panel_complete"
    if last["elapsed"] >= TARGET:
        return "done", "target_window"
    screen = history["screen"]
    candidates = []
    # Plan by the existence of a decision site, not by the direction of the difference.
    if screen["first"] or screen["later"]:
        candidates.append(("indep", "independent_tails"))
    if any(q["liaison"] for q in history.values()):
        candidates.append(("contact", "contact_before_harm"))
    if any(q["delegable"] for q in history.values()):
        candidates.append(("deleg", "first_delegation"))
    if any(q["discord"] and (q["first"] or q["later"]) for q in history.values()):
        candidates.append(("repeat", "fresh_streams"))
    todo = [(mode, why) for mode, why in candidates if mode not in seen]
    if not todo:
        return "done", "no_informative_fork" if len(history) == 1 else "diagnostics_complete"
    mode, why = todo[0]
    # Each unit has sixteen roots. Compare the same execution model against the observed
    # aggregate throughput. Fixed time uses measured setup through first claim.
    setup = sum(h["setup"] for h in history.values()) / len(history)
    throughput = sum(max(1, h["duration"] - h["setup"]) for h in history.values()) / sum(
        h["units"] for h in history.values()
    )
    # If nodes were lost at the barrier, use the more conservative observed speed.
    throughput = max(throughput, (last["duration"] - last["setup"]) / last["units"])
    remaining = TARGET - last["elapsed"]
    # An independent pair cannot reuse common tails. Account for saved calls measured in screen.
    if mode == "indep":
        throughput *= 1 + screen["saved_calls"] / max(1, screen["calls"])
    capacity = (remaining - setup) / throughput
    if capacity < MINIMUM - 0.5:
        return "done", "short_window"
    # Prefer substantial phases over frequent eight-node reloads. If the fleet is fast,
    # spend up to three additional rounds, one per distinct diagnostic.
    lanes = min(len(todo), 4 - len(history))
    groups = min(lanes, max(1, math.floor((remaining / (setup + 12 * throughput)) + 0.5)))
    n = round((remaining / groups - setup) / throughput)
    return mode + str(min(MAXIMUM, max(MINIMUM, n))), why
