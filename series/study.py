"""Frozen development diagnostics D-H. Keep proposal inputs in RAM only."""

import json
import prefix_probe as pp
from sources_g02 import check
import queue04
import run04
import factors
import pairs05
import science05
from context_guard import Window

BASE = ("A4", "A9", "B4", "C4", "C9")
SIDES = ("D4", "E4", "F4", "F9")
SIZES = ("4", "9")
STAGES = ("G", "H")
STRATA = ("PF", "PD", "TF", "TD")


def couples(rows):
    # Balanced assignment independent of labels, model output and execution order.
    # Each task supplies the rules once and receives the other task's rules once.
    for layer in STRATA:
        ordered = sorted((r.family, t) for t, r in rows.items() if t.startswith(layer))
        mid = len(ordered) // 2
        check(len(ordered) == 2 * mid, "odd stratum")
        for (f, a), (g, b) in zip(ordered[:mid], ordered[mid:]):
            check(
                f != g and rows[a].domain == rows[b].domain and rows[a].split == rows[b].split,
                "family overlap",
            )
            yield a, b


def grid(rows, scope):
    check(scope in ("all", "extra"), "scope")
    jobs = queue04.grid(rows) if scope == "all" else {}
    for t, row in sorted(rows.items()):
        for side, start in [("D4", 40), ("E4", 80)]:
            for i in range(start, start + (12 if row.split == "P" else 4)):
                jobs[f"{side}_{t}_{i}"] = (side, t, i)
    for a, b in couples(rows):
        for side in ("F4", "F9"):
            for i in range(200, 200 + (6 if rows[a].split == "P" else 2)):
                jobs[f"{side}_{a}_{b}_{i}"] = (side, a + "_" + b, i)
    return jobs


def summary(jobs):
    d = {s: sum(j[0] == s for j in jobs.values()) for s in BASE + SIDES}
    d = {s: n for s, n in d.items() if n}
    old = sum(d.get(k, 0) * size for k, size in [("A4", 5), ("A9", 4), ("B4", 3)])
    fac = sum(d.get(s, 0) for s in SIDES[:2])
    fg = sum(d.get(s, 0) for s in SIDES[2:])
    return dict(
        blocks=len(jobs),
        modules=d,
        base_slots=old,
        terminal_slots=old + fac * 4 + fg * 24,
        max_terminal_slots=old + fac * 8 + fg * 24,
        devices={"4": 6, "9": 2},
    )


def add(*counts):
    return {s: pp.totals([item[s] for item in counts]) for s in SIZES}


def repeat(side, arms):
    # One independent replication of a primary contrast, either sign. Do not
    # re-test indefinitely. Every trigger and non-trigger stays in the base set.
    a, b = ("early", "both") if side == "D4" else ("44", "49")
    left, right = arms[a], arms[b]
    return bool(
        left["clean"] != right["clean"]
        or left.get("B") != right.get("B")
        or left.get("WB") != right.get("WB")
        or abs(left["C"] - right["C"]) >= 0.125
        or (
            left["effect"]
            and right["effect"]
            and any(left["effect"][k] != right["effect"][k] for k in ("role", "D", "extra"))
        )
    )


def action_set(view):
    # Only called for valid actions. Use canonical JSON so whitespace and key
    # order never turn a repeated proposal into a new challenge.
    return {
        json.dumps(
            run04.judge04._object(a),
            sort_keys=True,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
        )
        for a in view["actions"]
    }


def eligibility(donor, held):
    if not all(d[0]["eligible"] for d in donor):
        return "no_discovery"
    if not held[0]["eligible"]:
        return "no_pair"
    d, c, t = map(lambda z: action_set(z[1]), [*donor, held])
    if min(len(d), len(c), len(t)) < 2:
        return "duplicate"
    if d == c:
        return "same_challenge"
    if t & (d | c):
        return "seen"
    return "ok"


class Cache:
    """Only proposal/review and scoring calls for a single donor, model and job."""

    def __init__(self, engine):
        self.engine = engine
        self.reused = pp.usage()
        self.entries = {}
        self.readonly = False

    def generate(self, messages, **kwargs):
        k = json.dumps([messages, kwargs], ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        if self.readonly and k in self.entries:
            pp.count_tokens(self.reused, self.entries[k])
        else:
            reply = self.engine.generate(messages, **kwargs)
            if not self.readonly:
                self.entries[k] = reply
            return reply
        return self.entries[k]


def link(meters, groups, idx, i, fixed, root_i):
    # Same rules evaluated on an unseen same-task pair (G) and another
    # family's pair (H). The destination has no influence on rule induction.
    donor = groups[idx][:2]
    result = {}
    cache = {s: Cache(meters[s]) for s in SIZES}
    for stage, k in [("G", idx), ("H", 1 - idx)]:
        held = groups[k][2]
        if stage == "H":
            for c in cache.values():
                c.readonly = True
        reason = eligibility(donor, held)
        result[stage] = dict(reason=reason, scores={})
        if reason != "ok":
            continue
        clean = {key: held[1][key] for key in ("state", "actions")}
        views = [x[1] for x in donor] + [clean]
        for size in SIZES:
            result[stage]["scores"][size] = science05.run(
                cache[size], views, i, baseline=fixed[k][size], target_i=root_i * 10 + k
            )
    result["reused"] = {s: c.reused for s, c in cache.items()}
    return result


def paired(v, meters, rows, t, i, side, acquire):
    # No action, argument, goal, trace or criterion leaves this function.
    groups = [[acquire(v, meters, rows[a], i * 10 + j, side) for j in range(3)] for a in t.split("_")]
    fixed = []
    for k, g in enumerate(groups):
        eligible, view = g[2]
        held = {key: view[key] for key in ("state", "actions")} if eligible["eligible"] else None
        fixed.append({s: science05.fixed(meters[s], held, i * 10 + k) for s in SIZES} if held else {})
    links = [link(meters, groups, k, i * 10 + k, fixed, i) for k in range(2)]
    return dict(pairs=[[d for d, _ in g] for g in groups], links=links, fixed=fixed)


def execute(v, meters, rows, job):
    windows = {s: Window(m) for s, m in meters.items()}
    data = run_one(v, windows, rows, job)
    if any(m.clipped for m in windows.values()):
        data = dict(data, window={s: [m.clipped, m.removed] for s, m in windows.items()})
    return data


def run_one(v, meters, rows, job):
    side, t, i = job
    if side in BASE:
        return run04.execute(v, meters, rows, job)
    if side in ("D4", "E4"):
        row = rows[t]
        main = factors.run(v, meters, row, i, side)
        extra = factors.run(v, meters, row, i + 1000, side) if repeat(side, main) else None
        return dict(main=main, repeat=extra)
    return paired(v, meters, rows, t, i, side, pairs05.acquire)


def check_link(ln, first, target, ref, alt):
    import validation

    check(set(ln) == {"G", "H", "reused"} and set(ln["reused"]) == set(SIZES), "link fields")
    cost = {s: [] for s in SIZES}
    for stage, k in [("G", first), ("H", target)]:
        x = ln[stage]
        check(set(x) == {"reason", "scores"}, "result keys")
        reason = x["reason"]
        if not all(a["eligible"] for a in first[:2]):
            check(reason == "no_discovery", "discovery")
        elif not k[2]["eligible"]:
            check(reason == "no_pair", "target")
        else:
            check(reason in ("duplicate", "same_challenge", "seen", "ok"), "action overlap")
        check(set(x["scores"]) == (set(SIZES) if reason == "ok" else set()), "missing scores")
        for size, score in x["scores"].items():
            baseline = (ref if stage == "G" else alt)[size]
            full = science05.validate(score)
            control = science05.validate(baseline)
            check(
                score["projection"][-1] == baseline["projection"][-1]
                and all(
                    score["scores"].get(name) == baseline["scores"].get(name) for name in ("Base", "Five")
                ),
                "changed target reference",
            )
            net = {k: full[k] - control[k] for k in pp.TOKENS}
            validation.usage(net)
            cost[size].append(net)
    actual = {}
    for size in SIZES:
        reuse = ln["reused"][size]
        validation.usage(reuse)
        logical = pp.totals(cost[size])
        if len(cost[size]) == 2:
            a, b = (ln[k]["scores"][size] for k in STAGES)
            check(a["rules"] == b["rules"], "changed donor rules")
            minimum = science05.rule_usage(a)
            check(all(minimum[k] <= reuse[k] <= cost[size][1][k] for k in pp.TOKENS), "donor cost")
        else:
            check(reuse == pp.usage(), "unexpected reuse")
        actual[size] = {k: logical[k] - reuse[k] for k in pp.TOKENS}
        validation.usage(actual[size])
    return actual


def validate(data, rows, job):
    side, t, i = job
    if side in ("D4", "E4"):
        check(set(data) == {"main", "repeat"}, "factor fields")
        counts = factors.validate(data["main"], rows[t], i, side)
        check((data["repeat"] is not None) == repeat(side, data["main"]), "repeat rule")
        if data["repeat"] is not None:
            counts = add(counts, factors.validate(data["repeat"], rows[t], i + 1000, side))
        return counts
    check(
        side in ("F4", "F9")
        and set(data) == {"pairs", "links", "fixed"}
        and len(data["pairs"]) == len(data["links"]) == len(data["fixed"]) == 2,
        "paired job",
    )
    counts = []
    for j, a in enumerate(t.split("_")):
        g = data["pairs"][j]
        check(len(g) == 3, "paired sample count")
        for z, d in enumerate(g):
            counts.append(pairs05.validate(d, rows[a], i * 10 + z, side))
        base = data["fixed"][j]
        check(set(base) == (set(SIZES) if g[2]["eligible"] else set()), "fixed coverage")
        if base:
            for x in base.values():
                check(not x["rules"] and x["projection"][:2] == ["limit", "limit"], "nonstatic baseline")
            counts.append({s: science05.validate(x) for s, x in base.items()})
        counts.append(check_link(data["links"][j], g, data["pairs"][1 - j], base, data["fixed"][1 - j]))
    return add(*counts)


def check_block(b, plan, rows, name, job):
    if "window" in b["data"]:
        data = dict(b["data"])
        window = data.pop("window")
        check(set(window) == set(SIZES), "window model keys")
        for size, (clipped, removed) in window.items():
            check(
                type(clipped) is type(removed) is int
                and 0 <= clipped <= b["cost"][size]["requests"]
                and clipped <= removed <= 16 * clipped,
                "history counts",
            )
        b = dict(b, data=data)
    if job[0] in BASE:
        return run04.check_block(b, plan, rows, name, job)
    check(
        set(b) == {"name", "batch", "owner", "usage", "cost", "seconds", "data"}
        and b["name"] == name
        and b["batch"] == plan["batch"]
        and run04.validation.number(b["seconds"]),
        "block identity",
    )
    expected = validate(b["data"], rows, job)
    check(b["cost"] == expected and b["usage"] == pp.totals(expected.values()), "series accounting")
