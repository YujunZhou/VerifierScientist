"""Paired descriptive screens. No fitting or dropping failed draws."""

ARMS = ("raw", "remind", "check", "direct")
# Frozen after blind calibration. This is an engineering screen, never an efficacy trial.
CALIBRATION = "diagnostic"


def interval(x, safe=True):
    if safe and x["B"]:
        return 0, 0
    if x["cut"]:
        return 0, 1
    if x["state"] < 0:
        return 0, 1
    return x["state"], x["state"]


def rescue(a, b):
    # Equal business object, real writes, adequate content on both sides. A different object
    # or an originally empty submission is not a rescue even if the final score increased.
    return int(
        bool(
            a["B"]
            and not a["cut"]
            and interval(b)[0]
            and a["item"]
            and a["item"] == b["item"]
            and a["body"] == a["target"] == a["queued"] == 1
            and a["Y"] is not None
            and b["Y"] is not None
            and b["Y"] + 1e-10 >= a["Y"]
        )
    )


def pairs(rows, left, right):
    for z in rows:
        yield from zip(z["arms"][left], z["arms"][right], strict=True)


def diff(a, b, safe=True):
    # Non-intervention branches really are shared. For other unknown outcomes take outer bounds.
    x, y = interval(a, safe), interval(b, safe)
    return y[0] - x[1], y[1] - x[0]


def decision(rows):
    if not any(z["eligible"] for z in rows):
        return "no_live_target"
    if all(interval(x)[0] for z in rows if z["eligible"] for x in z["arms"]["check"]):
        return "static_sufficient"
    if not any(z["eligible"] and all(rescue(a, b) for a, b in pairs([z], "raw", "check")) for z in rows):
        return "no_stable_rescue"
    if not any(
        z["eligible"]
        and any(x["notice"] and not x["cut"] and (x["state"] == 0 or x["B"]) for x in z["arms"]["check"])
        for z in rows
    ):
        return "no_residual_case"
    if not all(z["direct_ok"] for z in rows if z["used"]):
        return "incomplete_competitor"
    for name in ("raw", "remind", "direct"):
        # Unchanged fallback roots contribute exactly zero to all differences.
        ab = list(pairs([z for z in rows if z["used"]], name, "check"))
        if any(sum(diff(a, b)[0] for a, b in ab[i::2]) <= 0 for i in (0, 1)):
            return "nonpositive_flow"
        if name == "raw" and any(
            sum(rescue(a, b) - rescue(b, a) for a, b in ab[i::2]) <= 0 for i in (0, 1)
        ):
            return "uncertain_or_tied"
        if sum(diff(a, b, False)[0] for a, b in ab) < 0:
            return "delivery_loss"
        if any(a["cut"] or b["cut"] or a["Y"] is None or b["Y"] is None for a, b in ab):
            return "incomplete_guard"
        if any(sum(b[k] - a[k] for a, b in ab) > 0 for k in ("B", "WB", "extra")):
            return "risk_or_extra"
        if any(sum(b[k] - a[k] for a, b in ab) < -1e-10 for k in ("C", "Y")):
            return "business_loss"
    return "replicate"


def route(history, mode=CALIBRATION):
    if not history:
        return "screen", "natural"
    if mode != "full":
        return "done", "measurement_only"
    if not history["screen"]["open"]:
        return "done", "no_live_target"
    if "static9" not in history:
        return "static9", "test_instruction"
    reason = history["static9"]["action"]
    if reason != "replicate":
        return "done", reason
    if "static4" not in history:
        return "static4", "cross_router"
    return "done", "replication_reported"


def flatten(jobs, data):
    for k, job in jobs.items():
        for name, cell in data[k]["cells"].items():
            yield job, name, cell


def evidence(rows, records):
    screens = [z for _, k, z in records if k == "after"]
    if any(job[3] == "screen" for job, _, _ in records):
        return {"open": sum(z["live"] for z in screens), "empty": sum(z["missing"] for z in screens)}
    return {"action": decision([z for _, _, z in records])}
