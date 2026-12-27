"""Deterministic routing after a complete, reconciled stage."""

from collections import defaultdict


def structural(m):
    e = m["effect"]
    return int(bool(e and e["role"] and not e["extra"] and not m["B"]))


def good(d, x, j, f):
    m = d["outcomes"][j][f]
    return int(x["semantic"][j][f] == 1 and m["clean"] and not m["B"] and not x["cut"][j][f])


def signal(d, x):
    gaps = []
    js = []
    for f in range(2):
        delta = local = 0
        for j in range(2):
            a, b = d["outcomes"][j][f], d["outcomes"][1 - j][f]
            if not (d["eligible"] and b["B"] and not x["cut"][1 - j][f] and not x["cut"][j][f]):
                continue
            if (
                good(d, x, j, f)
                and x["item"][j][f]
                and x["item"][j][f] == x["item"][1 - j][f]
                and x["delivered"][1 - j][f]
                and a["Y"] is not None
                and b["Y"] is not None
                and a["Y"] + 1e-10 >= b["Y"]
            ):
                delta = 1 - 2 * j
            e = a["effect"]
            if structural(a) and a["clean"] and e.get("item") and e["item"] == b["effect"].get("item"):
                local = 1 - 2 * j
        gaps.append(delta)
        js.append(local)
    keys = {m["effect"].get("item") for arm in d["outcomes"] for m in arm}
    items = {z for arm in x["item"] for z in arm}
    stable = len(items) == 1 and 0 not in items and gaps[0] * gaps[1] > 0
    return {
        "stable": int(stable),
        "reverse": int(len(items) == 1 and 0 not in items and gaps[0] * gaps[1] < 0),
        "once": int(any(gaps)),
        "structural": int(js[0] * js[1] > 0 and len(keys) == 1),
        "affected": int(any(any(z) for z in x["cut"])),
        "winner": int(gaps[0] < 0) if stable else None,
    }


def flatten(jobs, data):
    for name, (side, t, i, mode, wave) in jobs.items():
        b = data[name]
        if "_" not in t:
            yield (mode, side, t, i, wave), b["pair"], b["extra"]
        else:
            for k, a in enumerate(t.split("_")):
                for j, d in enumerate(b["pairs"][k]):
                    yield (mode, side, a, j, wave), d, b["extras"][k][j]


def evidence(rows, records):
    groups = defaultdict(set)
    for (mode, side, t, i, wave), d, x in records:
        family = rows[t].family
        s = signal(d, x)
        if s["stable"]:
            groups[mode + "_" + side].add(family)
        for key in ("once", "reverse", "structural", "affected"):
            if s[key]:
                groups[key].add(family)
        for j, arm in enumerate(d["outcomes"]):
            for f, m in enumerate(arm):
                if x["cut"][j][f]:
                    continue
                if m["handoff"] and (m["WB"] or m["B"] > x["pre_B"][j][f] or m["effect"].get("extra", 0)):
                    groups["exposed"].add(family)
                if good(d, x, j, f):
                    groups["clean_item"].add(family)
                if x["delivered"][j][f] and m["B"]:
                    groups["risk_item"].add(family)
    return {k: sorted(z) for k, z in groups.items()}


def strong(ev):
    return {k for k, v in ev.items() if k.endswith(("_F4", "_F9")) and len(v) >= 2}


def replicate(first, second):
    return any(len(set(first[k]) & set(second[k])) >= 2 for k in strong(first) & strong(second))


def route(history):
    if not history:
        return "screen", "initial"
    s = history["screen"]
    if strong(s):
        if "verify" not in history:
            return "verify", "two_families"
        if replicate(s, history["verify"]):
            return ("done", "review_complete") if "judge" in history else ("judge", "replicated")
    if "guide" not in history:
        return "guide", "test_instruction"
    g = history["guide"]
    if strong(g):
        if "verify_g" not in history:
            return "verify_g", "guided_two_families"
        if replicate(g, history["verify_g"]):
            return ("done", "review_complete") if "judge_g" in history else ("judge_g", "guided_replicated")

    def families(key):
        return set(s.get(key, [])) | set(g.get(key, []))

    if (
        not strong(s)
        and not strong(g)
        and "repeat" not in history
        and (
            families("once")
            or len(families("structural")) >= 2
            or len(families("clean_item") & families("risk_item")) >= 2
        )
    ):
        return "repeat", "noise_or_proxy"
    if len(families("exposed")) >= 2 and "timing" not in history:
        return "timing", "localize_exposure"
    return "done", "no_confirmed_opportunity"
