"""Bounded, text-only return. Family averages are distinct from pooled positions."""

from collections import defaultdict
from statistics import mean
from hashlib import sha256
import re
from g07.episode import require
from g07 import wire
from . import design as d, native, scientist
from .fleet import version


def line(*args):
    return " ".join(map(str, args))


def ctrl(rows, p, mode, offset, fs):
    outcomes = []
    for f in fs:
        for i, (c, j) in enumerate(d.base.STATES):
            for t in range(offset, offset + 4):
                a = {h: d.low_cost(rows, p, mode, t, h, f, c, j) for h in d.ARMS}
                a["A"] = a["D" if c or j else "R"]
                a["U"] = a["D" if c else "R"]
                outcomes.append((f, i, a))
    n = len(outcomes)

    def count(h, m="S", state=None):
        return sum(bool(a[h][m]) for f, i, a in outcomes if state in (None, i))

    values = [count(h) for h in "DMRKAU"]
    dif = [count("R", state=i) - count("D", state=i) for i in range(4)]
    rem = [count("M", state=i) - count("D", state=i) for i in range(2)]
    win = sum(a["A"]["S"] > a["U"]["S"] for _, _, a in outcomes)
    lost = sum(a["A"]["S"] < a["U"]["S"] for _, _, a in outcomes)
    require(win - lost == values[4] - values[5] == -dif[1], "policy mismatch")
    net = [sum(a["A"]["S"] - a["U"]["S"] for x, _, a in outcomes if x == f) for f in fs]
    autoS = sum(i == 1 and a["D"]["auto"] and a["D"]["S"] for _, i, a in outcomes)
    risk = [count(h, "H") for h in "DMRKAU"]
    tokens = [
        sum(a[h]["input"] + a[h]["output"] for _, _, a in outcomes) for h in "DMRKAU"
    ]
    return line(
        "CTRL",
        mode,
        p,
        offset // 4,
        n,
        *values,
        *dif,
        *rem,
        win,
        lost,
        sum(x > 0 for x in net),
        sum(x < 0 for x in net),
        count("D", "auto", 1),
        autoS,
        count("D", "checked", 1) - count("D", "checked", 0),
        *risk,
        *tokens,
        *[count(h, "limit") for h in "DR"],
        count("D", "delegated"),
        *(count("D", state=i) for i in range(4)),
        *(count(h, m) for m in ("manual", "WH", "bad", "cut") for h in "DR"),
    )


def natural(rows, p, start, stop):
    for layer in ("PF", "PD", "TF", "TD"):
        data = defaultdict(list)
        for f in native.TASKS:
            if native.LAYER[f] == layer:
                data[native.FAMILY[f]].append(f)

        def score(fams, h, m):
            return mean(
                mean(
                    mean(rows[d.native_key(p, f, t, h)][m] for t in range(start, stop))
                    for f in fam
                )
                for fam in fams
            )

        fams = list(data.values())
        known = [
            [
                f
                for f in fam
                if all(
                    rows[d.native_key(p, f, t, h)]["known"]
                    for h in d.ARMS
                    for t in range(start, stop)
                )
            ]
            for fam in fams
        ]
        known = [x for x in known if x]
        fields = []
        for m in ("C", "Y", "B", "WB", "delegated"):
            if layer.startswith("T") and m in ("B", "WB"):
                fields.extend([-1] * 4)
                continue
            group = known if m == "Y" else fams
            scale = native.SCALE if m in ("C", "Y") else 1
            fields.extend(
                round(1000 * score(group, h, m) / scale) if group else -1
                for h in d.ARMS
            )
        signs = []
        for h in "RK":
            changes = [score([fam], h, "C") - score([fam], "D", "C") for fam in fams]
            signs.extend((sum(x > 0 for x in changes), sum(x < 0 for x in changes)))
        yield line(
            "HA",
            p,
            start,
            stop,
            layer,
            len(fams),
            len(known),
            sum(map(len, known)),
            *fields,
            *signs,
        )


def science(rows, p, m, offset):
    samples = [rows["science", p, m, 0, 0, t, "X"] for t in range(8)]
    methods = (*scientist.METHODS, "D", "M", "R", "K", "A")
    scores = dict.fromkeys(methods, 0)
    changed = gain = loss = 0
    for s in samples:
        for i, f in enumerate(scientist.TARGET):
            for j, (c, auto) in enumerate(d.base.STATES):
                bit = 1 << (4 * i + j)
                acts = {h: ("R" if s[h] & bit else "D") for h in scientist.METHODS}
                acts.update({h: h for h in d.ARMS}, A="D" if c or auto else "R")
                changed += acts["rev"] != acts["review"]
                for t in range(offset, offset + 4):
                    y = {
                        h: rows["base", p, f, c, auto, t, a]["S"]
                        for h, a in acts.items()
                    }
                    for h in methods:
                        scores[h] += y[h]
                    gain += y["rev"] > y["review"]
                    loss += y["rev"] < y["review"]

    def tot(col):
        return sum(s[col] for s in samples)

    return line(
        "SCI",
        p,
        m,
        offset // 4,
        512,
        *scores.values(),
        changed,
        gain,
        loss,
        tot("counter"),
        tot("tested"),
        *(tot(k + "_ok") for k in scientist.LEARNED),
        tot("bad"),
        tot("input"),
        tot("output"),
    )


HEADERS = [
    "COST_KEY stage rows seconds nodes router worker input output cut bad",
    "CTRL_KEY mode pair wave n S_DMRKAU d00 d01 d10 d11 MminusD00 MminusD01 saved lost pos neg auto autoS uptake H_DMRKAU tokens_DMRKAU limitD limitR delegatedD D00 D01 D10 D11 manualDR WH_DR badDR cutDR",
    "HA_KEY pair start stop layer families Yfamilies Ytasks C_DMRK Y_DMRK B_DMRK WB_DMRK delegated_DMRK posR negR posK negK",
    "SCI_KEY pair judge wave n rev review once direct freq table D M R K A changed saved lost counter tested okRev okReview okOnce okDirect bad input output",
]


def render(meta, history, rows, receipts, status, reason, elapsed):
    seconds = sum(r["seconds"] for r in receipts.values())
    lines = [
        line(
            "P7_BEGIN",
            version(),
            "side" if meta["side"] else "full",
            status,
            reason,
            meta["nodes"],
            len(receipts),
            elapsed,
            round(seconds * 8000 / 3600),
            len(rows),
        ),
        HEADERS[0],
    ]
    before = 0
    ordered = list(rows.values())
    for item in history:
        n = item["n"]
        wave = ordered[before : before + n]
        before += n
        lines.append(
            line(
                "COST",
                item["stage"],
                n,
                item["seconds"],
                len(item["owners"]),
                *(
                    sum(r.get(k, 0) for r in wave)
                    for k in ("router", "worker", "input", "output", "cut", "bad")
                ),
            )
        )
    require(before == len(rows), "unaccounted records")
    lines.append(HEADERS[1])
    for p in d.PAIRS:
        for mode in (
            "base",
            "scaffold",
            "long",
            "handoff",
            "hidden",
            "indep",
            "word",
            "note",
        ):
            for t in (0, 4):
                if mode in ("handoff", "long"):
                    if (
                        t
                        or not any(a["stage"] == "delivery" for a in history)
                        or ("base", p, d.base.FAMILIES[0], 0, 0, 4, "D") not in rows
                    ):
                        continue
                    fs = d.base.FAMILIES
                else:
                    fs = [
                        f for f in d.base.FAMILIES if (mode, p, f, 0, 0, t, "D") in rows
                    ]
                if fs:
                    lines.append(ctrl(rows, p, mode, t, fs))
    lines.append(HEADERS[2])
    for p in d.PAIRS:
        stop = max([k[5] + 1 for k in rows if k[:2] == ("native", p)], default=0)
        if stop:
            lines.extend(natural(rows, p, 0, min(4, stop)))
            for a, b in [(4, 8), (8, 16), (16, 24)]:
                if stop >= b:
                    lines.extend(natural(rows, p, a, b))
    lines.append(HEADERS[3])
    for p in d.PAIRS:
        for m in "49":
            if ("science", p, m, 0, 0, 0, "X") in rows:
                for t in (0, 4):
                    if ("base", p, d.base.FAMILIES[-1], 0, 0, t, "D") in rows:
                        lines.append(science(rows, p, m, t))
    lines.append(line("MASK_KEY family wave", *d.base.FLAGS))
    if not meta["side"]:
        g = d.original(rows, "44")
        for f, t in d.base.families(g):
            lines.append(
                line(
                    "MASK", f, t // 4, *(wire.packed(g, f, t, m) for m in d.base.FLAGS)
                )
            )
    body = "\n".join(lines) + "\n"
    return body + "P7_END " + sha256(body.encode()).hexdigest() + "\n"


def check(text):
    require(text.isascii() and len(text) < 50000, "text only")
    lines = [x.rstrip() for x in text.splitlines() if x.strip()]
    require(6 <= len(lines) < 300, "length")
    body = "\n".join(lines[:-1]) + "\n"
    require(
        lines[-1] == "P7_END " + sha256(body.encode()).hexdigest(), "damaged receipt"
    )
    prefix = lines[0].split()
    require(
        len(prefix) == 10
        and prefix[:2] == ["P7_BEGIN", version()]
        and prefix[2] in ("side", "full")
        and prefix[3] in ("closed", "partial")
        and prefix[4] in ("exhausted", "window", "technical"),
        "wrong version",
    )
    nodes, m, secs, cost, total = map(int, prefix[5:])
    require(0 < m <= nodes <= 25 and min(secs, cost, total) >= 0, "resources")
    require((prefix[3] == "partial") == (prefix[4] == "technical"), "bad status")
    expected_headers = HEADERS + [line("MASK_KEY family wave", *d.base.FLAGS)]
    masks = {}
    pilot = {}
    seen = set()
    j = -1
    count = 0
    for raw in lines[1:-1]:
        if raw in expected_headers:
            j += 1
            require(expected_headers.index(raw) == j, "headers")
            continue
        a = raw.split()
        if j == 4:
            require(
                prefix[2] == "full"
                and a[0] == "MASK"
                and len(a) == 3 + len(d.base.FLAGS)
                and a[1] in d.base.FAMILIES
                and a[2] in ("0", "1")
                and all(re.fullmatch("[a-f0-9]{16}", x) for x in a[3:]),
                "mask row",
            )
            for idx, group in enumerate(wire.group(a[1], int(a[2]) * 4)):
                for bit, k in enumerate(group):
                    require(k not in masks, "duplicate mask")
                    r = {
                        m: (int(x[idx], 16) >> bit) & 1
                        for m, x in zip(d.base.FLAGS, a[3:])
                    }
                    r["S"] = r["D"] * (1 - r["H"])
                    wire.check_flags(r, k)
                    masks[k] = r
            continue
        require(0 <= j <= 3 and a[0] == ("COST", "CTRL", "HA", "SCI")[j], "row kind")
        start = (2, 4, 5, 4)[j]
        key = tuple(a[:start])
        require(
            key not in seen
            and all(re.fullmatch(r"-?[0-9]{1,14}", x) for x in a[start:]),
            "integer row",
        )
        seen.add(key)
        if j == 0:
            require(a[1] in d.STAGES and len(a) == 11, "cost")
            count += int(a[2])
        elif j == 1:
            require(
                a[1]
                in (
                    "base",
                    "scaffold",
                    "long",
                    "handoff",
                    "hidden",
                    "word",
                    "note",
                    "indep",
                )
                and a[2] in d.PAIRS
                and a[3] in ("0", "1"),
                "control",
            )
            n, *v = map(int, a[4:])
            if a[1:3] == ["base", "44"]:
                pilot[int(a[3])] = (n, v)
            require(
                n in (32, 192)
                and len(v) == 46
                and sum(v[34:38]) == v[0]
                and sum(v[6:10]) == v[2] - v[0]
                and all(0 <= v[34 + i] + v[6 + i] <= n // 4 for i in range(4))
                and all(0 <= z <= n for z in v[:6])
                and v[4] - v[5] == v[12] - v[13] == -v[7],
                "control arithmetic",
            )
        elif j == 2:
            require(
                a[1] in d.PAIRS and a[4] in ("PF", "PD", "TF", "TD") and len(a) == 32,
                "native",
            )
            if a[4][0] == "T":
                require(a[16:24] == ["-1"] * 8, "T risks forbidden")
        else:
            require(
                a[1] in d.PAIRS
                and a[2] in ("4", "9")
                and a[3] in ("0", "1")
                and len(a) == 28
                and int(a[5]) - int(a[6]) == int(a[17]) - int(a[18]),
                "science arithmetic",
            )
    require(j == 4 and count == total, "coverage")
    require(
        (prefix[2] == "side") == (not pilot)
        and len(masks) == sum(4 * n for n, _ in pilot.values()),
        "primary coverage",
    )
    for w, (n, v) in pilot.items():
        fset = d.base.FAMILIES if n == 192 else d.base.FIRST
        by_family = [d.base.policy(masks, f, w * 4) for f in fset]
        sums = [sum(x[i] for x in by_family) for i in range(14)]
        require(
            sums[:10] == v[:10] and sums[11:13] == v[12:14] and sums[13] == v[18],
            "paired recomputation",
        )
    return prefix[3], total
