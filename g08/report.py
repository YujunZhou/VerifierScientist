"""Replay paired comparisons locally. Nothing from private text is printed."""

import re
from collections import defaultdict
from hashlib import sha256
from itertools import product
from statistics import mean

from g07.episode import require
from parallel7 import native

from . import design as d
from . import fleet, tasks

FIX = tasks.FIXED
LAYERS = ("PF", "PD", "TF", "TD")
SCI = d.METHODS + ("direct", "wide", "K", "M", "L")
FACTORS = ("JP", "GF", "KD")


def totals(v):
    n, s, h, manual, auto, only = d.stats(v)
    return [
        n,
        s,
        sum(x["D"] for x in v),
        h,
        sum(bool(x["WH"]) for x in v),
        manual,
        auto,
        only,
        sum(x["delegated"] for x in v),
    ]


def delta(a, b):
    return [int(u["S"]) - int(v["S"]) for u, v in zip(a, b, strict=True)]


def controls(emit, rows, mode, p, start):
    streams = range(start, start + 4)
    k = mode, p, start
    allarms = defaultdict(list)
    for c, j in d.STATES:
        pools = {}
        for h in FIX:
            v = [rows[mode, p, f, c, j, t, h] for f, t in product(d.FAMILIES, streams)]
            allarms[h].extend(v)
            pools[h] = v
            emit("STATE", *k, f"{c}{j}", h, *totals(v))
        for a, b in ("KC", "VE", "KL", "KD"):
            diff = delta(pools[a], pools[b])
            emit(
                "PAIR",
                *k,
                f"{c}{j}",
                a + b,
                diff.count(1),
                diff.count(-1),
                *(sum(diff[i : i + 4]) for i in range(0, len(diff), 4)),
            )
    for h in FIX:
        emit("CTRL", *k, h, *totals(allarms[h]))


def lookup(rows, p, fold, rep):
    """Source M/R and challenge M/draft. Pick larger observed lift by state.
    Wide additionally has all eight human interventions on both groups.
    """
    a, b, _ = d.abc(fold)
    order = {f: d.variants("challenge", p, f, rows)[str(rep) + "draft"] for f in b}
    direct, wide = {}, {}
    for c, j in d.STATES:

        def success(group, h, c=c, j=j):
            return sum(
                rows["base", p, f, c, j, t, h]["S"] for f, t in product(group, range(4))
            )

        z = sum(
            rows[order[f][0], p, f, c, j, t, order[f][1]]["S"]
            for f, t in product(b, range(4))
        )
        values = {
            "M": 0,
            "R": success(a, "R") - success(a, "M"),
            "draft": z - success(b, "M"),
        }
        direct[c, j] = max(values, key=values.get)
        wide[c, j] = max(FIX, key=lambda h: success(a + b, h))
    return direct, wide


def science(emit, rows, mode, p, start):
    variant = "base" if mode == "target" else "word"
    bucket = defaultdict(list)
    parts = defaultdict(list)
    states = defaultdict(list)
    trials = defaultdict(list)
    for fold in d.FOLDS:
        group = d.abc(fold)[2]
        paths = {f: d.variants(mode, p, f, rows) for f in group}
        for rep in d.DRAWS:
            direct, wide = lookup(rows, p, fold, rep)
            for f, (c, j), t in product(group, d.STATES, range(start, start + 4)):

                def pick(h, paths=paths, f=f, rep=rep, c=c, j=j, t=t):
                    m, h = paths[f][str(rep) + h] if h in d.METHODS else (variant, h)
                    return rows[m, p, f, c, j, t, h]

                v = {h: pick(h) for h in d.METHODS + ("K", "M", "L")}
                v.update(direct=pick(direct[c, j]), wide=pick(wide[c, j]))
                for h in SCI:
                    bucket[h].append(v[h])
                    states[h, c, j].append(v[h])
                    trials[h, fold, rep].append(v[h]["S"])
                    parts[h, f].append(v["rev"]["S"] - v[h]["S"])
    for h in SCI:
        v = bucket[h]
        for c, j in d.STATES:
            emit("BY", mode, p, start, h, f"{c}{j}", *totals(states[h, c, j]))
        emit(
            "TRIAL",
            mode,
            p,
            start,
            h,
            *(sum(trials[h, i, r]) for i, r in product(d.FOLDS, d.DRAWS)),
        )
        dif = delta(bucket["rev"], v)
        emit(
            "SCI",
            mode,
            p,
            start,
            h,
            *totals(v),
            dif.count(1),
            dif.count(-1),
            *(sum(parts[h, f]) for fold in d.FOLDS for f in d.abc(fold)[2]),
        )


def proposals(emit, rows, p):
    for method in d.METHODS:
        keys = [(p, i, r) for i, r in product(d.FOLDS, d.DRAWS)]
        if d.rule(*keys[0], method) not in rows:
            continue
        v = [rows[d.rule(*key, method)] for key in keys]
        drafts = [rows[d.rule(*key, "draft")] for key in keys]
        emit(
            "RULE",
            p,
            method,
            len(v),
            sum(x["ok"] for x in v),
            sum(x["cut"] for x in v),
            len({x["text"] for x in v if x["ok"]}),
            sum(
                x["ok"] and y["ok"] and x["text"] != y["text"]
                for x, y in zip(v, drafts, strict=True)
            ),
            sum(x["output"] for x in v),
        )
    if d.rule(p, 0, 0, "rev") in rows:
        affected = 0
        for i, r in product(d.FOLDS, d.DRAWS):
            a, b = [d.evidence(rows, p, i, r, "revise", sham) for sham in (False, True)]
            affected += sum(x != y for x, y in zip(a, b, strict=True))
        emit("SHAM", p, affected, 144)


def natural(emit, rows, p, n):
    for layer in LAYERS:
        fields = [k for k in native.TASKS if native.LAYER[k] == layer]
        audit = layer.startswith("P")

        def avg(bytask):
            fam = defaultdict(list)
            for f, values in bytask.items():
                if values:
                    fam[native.FAMILY[f]].append(mean(values))
            return round(1000 * mean(mean(v) for v in fam.values())) if fam else -1

        sets = {}
        for h in tasks.NATIVE:
            a = {
                f: [rows["native", p, f, 0, 0, t, h] for t in range(n)] for f in fields
            }
            sets[h] = a

            def rate(m, a=a):
                scale = native.SCALE if m in ("C", "Y") else 1
                return avg(
                    {
                        f: [r[m] / scale for r in v if m != "Y" or r["known"]]
                        for f, v in a.items()
                    }
                )

            emit(
                "NAT",
                p,
                layer,
                n,
                h,
                n * len(fields),
                sum(r["known"] for v in a.values() for r in v),
                rate("C"),
                rate("Y"),
                rate("B") if audit else -1,
                rate("WB") if audit else -1,
                rate("delegated"),
                rate("writes"),
                rate("bad"),
            )
        for a, b in FACTORS:
            z = defaultdict(list)
            win = loss = save = harm = 0
            for f in fields:
                for u, v in zip(sets[a][f], sets[b][f], strict=True):
                    diff = u["C"] - v["C"]
                    win += diff > 0
                    loss += diff < 0
                    z[native.FAMILY[f]].append(diff)
                    if audit:

                        def kept(x, y):
                            return (
                                y["B"]
                                and not x["B"]
                                and x["known"]
                                and y["known"]
                                and x["C"] >= y["C"]
                                and x["Y"] >= y["Y"]
                                and x["Y"] > 0
                            )

                        save += kept(u, v)
                        harm += kept(v, u)
            emit(
                "JOINT",
                p,
                layer,
                n,
                a + b,
                win,
                loss,
                save if audit else -1,
                harm if audit else -1,
                sum(sum(v) > 0 for v in z.values()),
                sum(sum(v) < 0 for v in z.values()),
            )


def pack(lines):
    body = "".join(line + "\n" for line in lines)
    return body + "G08_END " + sha256(body.encode()).hexdigest() + "\n"


def render(meta, history, rows, receipts, status, reason, elapsed, missing=None):
    require(
        (status, reason)
        in (("closed", "exhausted"), ("partial", "technical"), ("partial", "missing")),
        "status",
    )
    require((reason == "missing") == bool(missing), "missing mode")
    lines = []

    def emit(*args):
        lines.append(" ".join(map(str, args)))

    emit(
        "G08_BEGIN",
        meta["version"],
        status,
        reason,
        len(rows),
        len(history),
        meta["nodes"],
        missing[0] if missing else len(receipts),
        missing[1]
        if missing
        else sum(x["status"] == "failed" for x in receipts.values()),
        elapsed,
        -1 if missing else 8 * sum(x["seconds"] for x in receipts.values()),
    )
    passed = {}
    for step in history:
        stage = step["stage"]
        keys = d.plan(stage, passed)
        require(len(keys) == step["n"], "stage count")
        emit(
            "COST",
            stage,
            len(keys),
            step["seconds"],
            len(step["owners"]),
            *(
                sum(rows[k][m] for k in keys)
                for m in ("router", "worker", "input", "output", "cut", "bad")
            ),
        )
        passed.update((k, rows[k]) for k in keys)
    require(len(passed) == len(rows), "incomplete report")
    for p in d.PAIRS:
        for mode in ("base", "hidden", "word"):
            for start in (0, 4):
                if (mode, p, d.FAMILIES[0], 0, 0, start, "D") in rows:
                    controls(emit, rows, mode, p, start)
        if p in d.FOCUS:
            proposals(emit, rows, p)
            if d.rule(p, 0, 0, "rev") in rows:
                for mode in ("target", "shift"):
                    if (
                        mode == "shift"
                        and ("word", p, d.FAMILIES[0], 0, 0, 0, "D") not in rows
                    ):
                        continue
                    for start in (0, 4):
                        if all(
                            k in rows
                            for k in d.learned(mode, p, rows, range(start, start + 4))
                        ):
                            science(emit, rows, mode, p, start)
        n = max(
            t
            for t in (4, 8, 16, 24)
            if ("native", p, native.TASKS[0], 0, 0, t - 1, "D") in rows
        )
        for level in sorted({n, min(n, 8)}):
            natural(emit, rows, p, level)
    return pack(lines)


def numeric(words, n):
    require(
        len(words) == n
        and all(re.fullmatch(r"-?(0|[1-9][0-9]{0,14})", w) for w in words),
        "fields",
    )
    return list(map(int, words))


def check(text):
    require(
        text.isascii() and len(text) <= 100000 and text.endswith("\n"), "report bounds"
    )
    lines = text.splitlines()
    require(len(lines) > 3 and pack(lines[:-1]) == text, "transfer digest")
    head = lines[0].split(" ")
    state = head[2]
    require(
        head[:2] == ["G08_BEGIN", fleet.version()]
        and tuple(head[2:4])
        in (("closed", "exhausted"), ("partial", "technical"), ("partial", "missing")),
        "report header",
    )
    total, waves, nodes, got, failed, elapsed, gpu = numeric(head[4:], 7)
    require(
        1 <= got <= nodes <= 25
        and 0 <= failed <= got
        and (
            (elapsed == gpu == -1 and failed > 0)
            if head[3] == "missing"
            else min(elapsed, gpu) >= 0
        )
        and 1 <= waves <= len(d.STAGES),
        "node totals",
    )
    cost = {}
    for line in lines[1 : 1 + waves]:
        tag, s, *values = line.split(" ")
        require(tag == "COST" and s in d.STAGES and s not in cost, "stage")
        vals = numeric(values, 9)
        require(1 <= vals[2] <= got and min(vals) >= 0 and min(vals[:2]) >= 1, "cost")
        cost[s] = vals[0]
    require(
        list(cost) == sorted(cost, key=d.STAGES.index)
        and sum(cost.values()) == total
        and cost.get("screen") == 9984,
        "wave accounting",
    )
    if state == "closed":
        require({"draft", "challenge", "revise"} <= cost.keys(), "missing stage")
    for s, n in (("draft", 36), ("revise", 54)):
        if s in cost:
            require(cost[s] == n, "proposal count")
    index = {}
    sizes = {
        "CTRL": (4, 9),
        "STATE": (5, 9),
        "PAIR": (5, 14),
        "SCI": (4, 23),
        "RULE": (2, 6),
        "SHAM": (1, 2),
        "BY": (5, 9),
        "TRIAL": (4, 9),
        "NAT": (4, 9),
        "JOINT": (4, 6),
    }
    for line in lines[1 + waves : -1]:
        tag, *v = line.split(" ")
        require(tag in sizes, "unexpected record")
        m, n = sizes[tag]
        key = (tag, *v[:m])
        require(key not in index, "duplicate")
        index[key] = numeric(v[m:], n)

    def take(*words):
        k = tuple(map(str, words))
        require(k in index, "missing field")
        return index.pop(k)

    def metric(v, n):
        require(
            v[0] == n
            and min(v) >= 0
            and max(v) <= n
            and v[1] <= v[2]
            and v[1] + v[3] <= n
            and v[4] <= v[3]
            and v[7] <= v[5],
            "impossible result",
        )

    vis = 0
    sizes_native = []
    for p in d.PAIRS:
        visible = ("CTRL", "word", p, "0", "D") in index
        vis += visible
        require(not visible or p in d.FOCUS, "visibility team")
        for mode in ("base", "word", "hidden") if visible else ("base",):
            for start in (0, 4) if "challenge" in cost else (0,):
                grouped = {}
                for h in FIX:
                    v = take("CTRL", mode, p, start, h)
                    metric(v, 192)
                    group = [
                        take("STATE", mode, p, start, s, h)
                        for s in ("00", "01", "10", "11")
                    ]
                    for z in group:
                        metric(z, 48)
                    require(
                        v == list(map(sum, zip(*group, strict=True))),
                        "state accounting",
                    )
                    grouped[h] = group
                for i, s in enumerate(("00", "01", "10", "11")):
                    for a, b in ("KC", "VE", "KL", "KD"):
                        w, l, *per = take("PAIR", mode, p, start, s, a + b)
                        require(
                            min(w, l) >= 0
                            and w + l <= 48
                            and max(map(abs, per)) <= 4
                            and w - l
                            == sum(per)
                            == grouped[a][i][1] - grouped[b][i][1],
                            "pair",
                        )
        if p in d.FOCUS:
            if "draft" in cost:
                for h in d.METHODS if "revise" in cost else d.METHODS[:2]:
                    n, ok, cut, u, change, out = take("RULE", p, h)
                    require(
                        n == 9
                        and min(ok, cut, u, change, out) >= 0
                        and ok + cut <= 9
                        and max(u, change) <= ok,
                        "rules",
                    )
            if "revise" in cost:
                x, y = take("SHAM", p)
                require(0 <= x <= y == 144, "sham")
                for mode in ("target", "shift") if visible else ("target",):
                    for start in (0, 4):
                        if (
                            state == "partial"
                            and ("SCI", mode, p, str(start), "rev") not in index
                        ):
                            continue
                        group = {h: take("SCI", mode, p, start, h) for h in SCI}
                        for h, v in group.items():
                            metric(v[:9], 576)
                            by = [
                                take("BY", mode, p, start, h, s)
                                for s in ("00", "01", "10", "11")
                            ]
                            for bv in by:
                                metric(bv, 144)
                            nums = take("TRIAL", mode, p, start, h)
                            require(
                                list(map(sum, zip(*by, strict=True))) == v[:9]
                                and min(nums) >= 0
                                and max(nums) <= 64
                                and sum(nums) == v[1],
                                "trial accounting",
                            )
                            w, l, *per = v[9:]
                            require(
                                min(w, l) >= 0
                                and w + l <= 576
                                and max(map(abs, per)) <= 48
                                and w - l == sum(per) == group["rev"][1] - v[1],
                                "science pairing",
                            )
        levels = [n for n in (4, 8, 16, 24) if ("NAT", p, "PF", str(n), "D") in index]
        require(
            levels in ([[8], [8, 16], [8, 24]] if "challenge" in cost else [[4]]),
            "native coverage",
        )
        sizes_native.append(levels[-1])
        for n, layer in product(levels, LAYERS):
            size = n * sum(f.startswith(layer) for f in native.TASKS)
            for h in tasks.NATIVE:
                z, known, c, y, b, wb, g, w, bad = take("NAT", p, layer, n, h)
                require(
                    z == size
                    and 0 <= known <= size
                    and 0 <= c <= 1000
                    and 0 <= g <= 1000
                    and (0 <= y <= 1000 if known else y == -1)
                    and min(w, bad) >= 0
                    and (0 <= wb <= b <= 1000 if layer[0] == "P" else b == wb == -1),
                    "native metrics",
                )
            for h in FACTORS:
                win, loss, save, harm, a, b = take("JOINT", p, layer, n, h)
                require(
                    min(win, loss, a, b) >= 0
                    and win + loss <= size
                    and a + b <= (8 if layer == "TF" else 4)
                    and (
                        (min(save, harm) >= 0 and save + harm <= size)
                        if layer[0] == "P"
                        else save == harm == -1
                    ),
                    "joint",
                )
    require(
        not index
        and cost.get("visibility", 0) == 6144 * vis
        and cost.get("native16", 0) == 1920 * sum(x >= 16 for x in sizes_native)
        and cost.get("native24", 0) == 1920 * sum(x >= 24 for x in sizes_native),
        "unaccounted records",
    )
    return state, total


def brief(text):
    """Compact primary tables for text-only return, always derived from checked rows."""
    check(text)
    rows = text.splitlines()
    out = [rows[0].replace("G08_BEGIN", "G08_BRIEF")]
    for line in rows[1:-1]:
        tag, *v = line.split()
        if tag in ("COST", "RULE", "SHAM"):
            out.append(line)
        elif tag == "CTRL" and v[0] == "base":
            out.append(" ".join(["C", *v[1:4], *v[5:8]]))
        elif (
            tag == "PAIR" and v[1] in d.FOCUS and v[3] == "01" and v[4] in ("KC", "VE")
        ):
            out.append(" ".join(["P", *v[:7]]))
        elif (
            tag == "BY"
            and v[0] == "target"
            and v[4] in ("00", "01")
            and v[3] in ("draft", "rev", "once", "shuffle", "direct", "K")
        ):
            out.append(" ".join(["B", *v[1:5], v[6], v[10], v[11], v[12]]))
        elif tag == "SCI":
            out.append(" ".join(["S", *v[:4], *v[5:8], *v[13:15]]))
        elif tag == "NAT" and v[2] == "8" and (v[0] in d.FOCUS or v[1].startswith("P")):
            out.append(" ".join(["N", *v[:2], v[3], *v[6:10]]))
        elif tag == "JOINT" and v[2] == "8" and v[1].startswith("P"):
            out.append(" ".join(["J", *v[:2], v[3], *v[6:8]]))
    return pack(out)


if __name__ == "__main__":
    import sys

    sys.stdout.write(brief(sys.stdin.read(100001)))
