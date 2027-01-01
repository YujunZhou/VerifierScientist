"""G10 增量匿名计数。无任务包依赖，不读取请求、轨迹或模型文本。"""

import re
from collections import Counter
from fractions import Fraction
from functools import cache
from math import lcm

CORE = ("ok", "need", "done", "wrong", "extra", "bad", "look")
HA = ("C", "Y", "known", "early", "delegate", "direct", "final", "missing", "reused")
RISK = ("B", "WB", "any", "prior", "prior_any")
JOINT = ("joint", "jointB")
UCI = ("numeric", "delegate")
SIMPLE = tuple("DFRK")
MAIN = tuple("DFRKAVWXCI")
TRANSFER = tuple("t" + k for k in "AVWXCI")
ARMS = {
    "D": (SIMPLE,),
    "C": (tuple("DFRKA"),),
    "M": (MAIN, MAIN + TRANSFER),
    "Q": (("q0", "q1", "q2"),),
    "P": (tuple("p" + x for x in "01234"),),
    "A": (tuple("a" + x for x in "0123"),),
    "J": (SIMPLE, SIMPLE + ("tV", "tI")),
    "L": (SIMPLE, SIMPLE + ("tV", "tI")),
    "H0": (tuple("DFRKNP"),),
    "H": (tuple("DFRKNP"), tuple("DFRKNP") + tuple("t" + k for k in "AVWXI")),
    "U0": (tuple("DFK"),),
    "U1": (("tA", "tV", "tI"),),
}
DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# 分来源、团队、工作流、流的配对向量。记录顺序见 REPORT.md。
PRIMARY = ("ok", "done", "wrong", "bad")
MECHANISM = {
    "I": "wrongid",
    "R": "repeat",
    "X": "reject",
    "S": "stop",
    "Q": "reads",
    "W": "worker_read",
}
SPECIAL = {
    "P": {"P": "reached", "F": "followed"},
    "L": {"D": "delayed", "C": "changed", "H": "refreshed"},
}
WEIGHTED = ("ok", "need", "done", "bad", "C")


def _check(ok):
    if not ok:
        raise ValueError("invalid G10 anonymous statistics")


def _plus(values, more):
    _check(len(values) == len(more))
    for i, val in enumerate(more):
        values[i] += val


def _layout(module, rows):
    _check(module in ARMS)
    for allowed in ARMS[module]:
        if set(allowed) == set(rows):
            return allowed
    raise ValueError("invalid G10 arm panel")


def _columns(src, layer):
    if src == "H":
        return CORE + HA + (RISK + JOINT if layer in ("PF", "PD") else ())
    return CORE + (UCI if src == "U" else ())


@cache
def _weights(module, layer):
    # 只读代码内的母题映射及登记规则。H0 与正式 H 不共享流。
    from . import ha, plan

    names = {
        k: v
        for k, v in ha.families().items()
        if k.startswith(layer) and (module == "H" or plan._pilot(k))
    }
    sizes = Counter(names.values())
    unit = lcm(*sizes.values())
    families = sorted(sizes)
    order = {k: (unit // sizes[v], families.index(v)) for k, v in names.items()}
    repetitions = 2 if module == "H0" else 8
    return (
        order,
        len(families),
        repetitions * len(names),
        repetitions * unit * len(families),
    )


def _native(group, flow, rows):
    mapping, count, _, _ = _weights(group["module"], flow[:2])
    _check(flow in mapping)
    weight, family = mapping[flow]
    names = WEIGHTED + (RISK[:3] + JOINT if flow.startswith("P") else ())
    totals = group.setdefault("weighted", {})
    # 每个母题只需另记业务 Y 和可测分母，不存逐题风险。
    for arm, runs in rows.items():
        entry = totals.setdefault(
            arm, {"all": [0] * len(names), "y": [[0, 0] for _ in range(count)]}
        )
        _plus(entry["all"], [weight * sum(r[k] for r in runs) for k in names])
        _plus(entry["y"][family], [sum(r[k] for r in runs) for k in ("Y", "known")])


def _family_line(head, layer, group, arms):
    _, count, expected, denominator = _weights(group["module"], layer)
    ns = {row[0] for row in group["arms"].values()}
    _check(len(ns) == 1 and max(ns) <= expected)
    if ns != {expected}:
        return []
    entries = []
    for arm in arms:
        entry = group["weighted"][arm]
        vals, y = entry["all"], entry["y"]
        _check(
            len(vals) == len(WEIGHTED) + (5 if layer.startswith("P") else 0)
            and len(y) == count
            and all(len(pair) == 2 for pair in y)
            and all(type(v) is int and v >= 0 for v in vals)
            and all(type(v) is int and v >= 0 for pair in y for v in pair)
        )
        known = [Fraction(s, n) for s, n in y if n]
        mean = sum(known, Fraction()) / len(known) if known else Fraction()
        entries.append(
            arm
            + "="
            + ",".join(
                map(
                    str,
                    [
                        *vals,
                        len(known),
                        mean.numerator,
                        mean.denominator if known else 0,
                    ],
                )
            )
        )
    return [f"{head} G{count}/{denominator} " + " ".join(entries)]


def _mechanism(module, rows):
    keys = MECHANISM | SPECIAL.get(module, {})
    if not any(
        k in row for runs in rows.values() for row in runs for k in keys.values()
    ):
        return {}
    values = {}
    for arm, runs in rows.items():
        _check(
            all(
                type(row.get(k)) is int and row[k] >= 0
                for row in runs
                for k in keys.values()
            )
        )
        counts = {code: sum(row[key] for row in runs) for code, key in keys.items()}
        counts["U"] = sum(bool(r["look"] and (r["wrong"] or r["extra"])) for r in runs)
        if module == "L":
            counts["G"] = sum(bool(r["changed"] and r["refreshed"]) for r in runs)
            counts["K"] = sum(bool(r["changed"] and r["ok"]) for r in runs)
        values[arm] = counts
    return values


def _base36(value):
    _check(type(value) is int and value >= 0)
    result = ""
    while value:
        value, digit = divmod(value, 36)
        result = DIGITS[digit] + result
    return result or "0"


def _mechanism_line(head, group, arms):
    results = group["mechanism"]
    if not results:
        return []
    module = group["module"]
    extra = SPECIAL.get(module, {})
    names = [*MECHANISM, "U", *extra] + (["G", "K"] if module == "L" else [])
    _check(
        set(results) == set(arms)
        and all(set(v) == set(names) for v in results.values())
    )
    by_key = {}
    for key in names:
        values = [_base36(results[arm][key]) for arm in arms]
        if key == "P":
            _check(len(set(values)) == 1)
            values = values[:1]
        if key == "F":
            _check(
                all(
                    value == "0"
                    for arm, value in zip(arms, values, strict=True)
                    if arm != "p3"
                )
            )
            values = [values[arms.index("p3")]]
        if key in extra or any(v != "0" for v in values):
            by_key[key] = values
    if not by_key:
        return []
    width = max(len(v) for values in by_key.values() for v in values)
    chunks = [
        key + "=" + "".join(v.zfill(width) for v in values)
        for key, values in by_key.items()
    ]
    return [f"{head} Z{width} " + " ".join(chunks)]


def _diff(rows, method, opponent, t):
    delta = rows[method][t]["ok"] - rows[opponent][t]["ok"]
    return [int(delta > 0), int(delta < 0)]


def _pair(rows, best, t):
    n = rows[best][t]["need"]
    _check(all(row[t]["need"] == n for row in rows.values()))
    paths = ("", "t") if "tV" in rows else ("",)
    ordered = [best, "V", "I"] + (["tV", "tI"] if "tV" in rows else [])
    metrics = [rows[k][t][m] for k in ordered for m in PRIMARY]
    contrasts = [
        value
        for path in paths
        for rival in (best, path + "I", path + "W", path + "X")
        for value in _diff(rows, path + "V", rival, t)
    ]
    return [1, n, *metrics, *contrasts]


def add(stats, job, rows):
    src, module, flow = job["src"], job["module"], job["flow"]
    router, worker, stream = (job[k] for k in ("router", "worker", "stream"))
    _check(
        type(router) is int
        and router in (4, 9)
        and type(worker) is int
        and worker in (4, 9)
        and type(stream) is int
        and 0 <= stream <= 4
    )
    if src == "H":
        _check(
            module in ("H0", "H")
            and type(flow) is str
            and re.fullmatch(r"[PT][FD][0-9]{2}", flow)
        )
        layer = flow[:2]
        if layer.startswith("P"):
            rows = {
                arm: [
                    dict(
                        r, joint=r["ok"] * (1 - r["any"]), jointB=r["ok"] * (1 - r["B"])
                    )
                    for r in runs
                ]
                for arm, runs in rows.items()
            }
    elif src == "U":
        _check(module in ("U0", "U1"))
        layer = "U"
    else:
        _check(
            src in ("W", "R")
            and module in tuple("DCMPLAJQ")
            and (stream == 0 or (module == "M" and stream == 1))
            and type(flow) is int
            and 0 <= flow < (24 if src == "W" else 16)
        )
        layer = src
    arms = _layout(module, rows)
    cols = _columns(src, layer)
    for runs in rows.values():
        _check(len(runs) == 2)
        for r in runs:
            _check(
                all(type(r[k]) is int and r[k] >= 0 for k in cols)
                and r["ok"] <= 1
                and r["need"] <= 1
            )
            if src == "H":
                _check(r["risk"] == int(layer.startswith("P")))
                if layer.startswith("P"):
                    _check(r["WB"] <= r["B"] <= r["any"] <= 1)
    paired = module == "M"
    measures = _mechanism(module, rows) if src in ("W", "R") else {}
    best = job.get("best", "D") if paired else "D"
    _check(best in SIMPLE)
    vectors = [_pair(rows, best, t) for t in range(2)] if paired else []
    code = f"{layer}{router}{worker}"
    group = stats.setdefault(
        code,
        {
            "module": module,
            "best": best,
            "arms": {k: [0] * (1 + len(cols)) for k in arms},
            "pairs": {},
            "repeat": int(paired and stream == 1),
            "mechanism": {a: dict.fromkeys(v, 0) for a, v in measures.items()},
        },
    )
    _check(
        group["module"] == module
        and group["best"] == best
        and group["arms"].keys() == rows.keys()
        and group["repeat"] == int(paired and stream == 1)
        and group["mechanism"].keys() == measures.keys()
    )
    if src == "H":
        _native(group, flow, rows)
    for arm, values in measures.items():
        for name, val in values.items():
            group["mechanism"][arm][name] += val
    for arm in arms:
        _plus(group["arms"][arm], [2, *(sum(r[k] for r in rows[arm]) for k in cols)])
    for t, vector in enumerate(vectors):
        key = f"{stream}{flow:02}{t}"
        _plus(group["pairs"].setdefault(key, [0] * len(vector)), vector)


def _compact(values):
    if all(v < len(DIGITS) for v in values):
        return "".join(DIGITS[v] for v in values)
    return "(" + ".".join(map(str, values)) + ")"


def render(stage, stats):
    """校验落盘的结构，输出仅含冻结代码与非负计数。"""
    _check(
        type(stage) is str
        and re.fullmatch(r"(?:[WR][0DCMBPLAJQdv]|H[0H]?|U[01D])", stage)
    )
    lines = []
    for code in sorted(stats):
        _check(type(code) is str and re.fullmatch(r"(?:[WRU]|[PT][FD])[49]{2}", code))
        group = stats[code]
        module, best = group["module"], group["best"]
        arms = _layout(module, group["arms"])
        _check(best in SIMPLE)
        head = f"{stage} {code}"
        layer = code[:-2]
        if layer in ("W", "R"):
            suffix = (
                "B"
                if group["repeat"]
                else ("0" if stage.endswith("0") and module == "D" else module)
            )
            _check(stage == layer + suffix)
        width = 1 + len(
            _columns("H" if layer in ("PF", "PD", "TF", "TD") else layer, layer)
        )
        entries = []
        for arm in arms:
            counts = group["arms"][arm]
            _check(
                len(counts) == width and all(type(v) is int and v >= 0 for v in counts)
            )
            entries.append(arm + "=" + ",".join(map(str, counts)))
        lines.append(head + " " + " ".join(entries))
        if layer in ("PF", "PD", "TF", "TD"):
            lines.extend(_family_line(head, layer, group, arms))
        elif layer in ("W", "R"):
            lines.extend(_mechanism_line(head, group, arms))
        pairs = group["pairs"]
        if not pairs:
            continue
        _check(module == "M")
        for key, counts in pairs.items():
            _check(
                type(key) is str
                and re.fullmatch("[0-4][0-9]{2}[01]", key)
                and int(key[0]) == group["repeat"]
                and len(counts) == (38 if "tV" in arms else 22)
                and all(type(v) is int and v >= 0 for v in counts)
            )
        suffixes = sorted({key[:3] for key in pairs})
        items = [
            key + "=" + "/".join(_compact(pairs[key + t]) for t in "01")
            for key in suffixes
        ]
        for pos in range(0, len(items), 4):
            lines.append(f"{head} Q{best} " + " ".join(items[pos : pos + 4]))
    return lines
