"""G11 单来源匿名配对表。只消费已评分的数值，绝不输出请求、策略或逐题记录。"""

from itertools import groupby
import json
from math import fsum, prod, sqrt

from . import protocol as p

METHODS = p.FIXED + ("draw",) + p.CHOICES + p.OPEN
NEW = ("contrast", "minimal", "preserve", "disagree", "transfer")
PROPOSALS = tuple(prefix + key for prefix in ("gen_", "x_") for key in NEW)
CONTROLS = tuple(m for m in METHODS if m not in PROPOSALS)
RISK = ("S", "PF", "PD")
KEYS = ("ok", "bad", "score", "risk", "wrisk")
EPS = 1e-12


def _require(ok):
    if not ok:
        raise ValueError("G11 report panel")


def _validate(src, rows):
    _require(src in p.SOURCES and type(rows) is list and rows)
    seen, families, waves = set(), {}, set()
    for row in rows:
        _require(type(row) is dict and row.get("src", src) == src)
        c, f, t = (row.get(k) for k in ("case", "family", "stream"))
        _require(type(c) is str and c and type(f) is str and f)
        _require(type(t) is int and t in p.WAVES and (c, t) not in seen)
        _require(families.setdefault(c, f) == f)
        seen.add((c, t))
        waves.add(t)
        arms, choices = row.get("arms"), row.get("choices")
        _require(type(arms) is dict and arms.keys() == set(METHODS))
        _require(type(choices) is dict and choices.keys() == set(p.CHOICES))
        for x in choices.values():
            _require(type(x) in (int, float) and (x == -1 or 0 <= x <= 1))
        for m in arms.values():
            _require(
                type(m) is dict
                and all(type(m.get(k)) in (float, int) and 0 <= m[k] <= 1 for k in KEYS)
            )
            _require(m["ok"] + m["bad"] <= 1 + EPS and m["wrisk"] <= m["risk"] + EPS)
            _require(src in RISK or m["risk"] == m["wrisk"] == 0)
    # 允许单波、完整双波或配对子样本。不可把部分二波与完整首波混合。
    _require(len(seen) == len(families) * len(waves))
    return sorted(waves), len(families)


def _mean(values):
    return fsum(values) / len(values)


def _difference(a, b):
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    n = len(diffs)
    avg = _mean(diffs)
    pos = sum(x > EPS for x in diffs)
    neg = sum(x < -EPS for x in diffs)
    out = dict(delta=avg, signs=[pos, n - pos - neg, neg], se=None, leave_one_out=None)
    if n > 1:
        out["se"] = sqrt(fsum((x - avg) ** 2 for x in diffs) / (n * (n - 1)))
        out["leave_one_out"] = [
            (fsum(diffs) - z) / (n - 1) for z in (max(diffs), min(diffs))
        ]
    return out


def _states(m):
    # 0 确认失败，1 确认通过，2 未知。抽签法保留期望质量，无额外采样。
    mass = (max(0, 1 - m["ok"] - m["bad"]), m["ok"], m["bad"])
    return tuple((i, v) for i, v in enumerate(mass) if v)


class _Study:
    def __init__(self, src, rows):
        self.waves, self.cases = _validate(src, rows)
        self.src = src
        self.rows = ordered = sorted(
            rows, key=lambda r: (r["family"], r["case"], r["stream"])
        )
        self.n = len(ordered)
        groups = [list(g) for _, g in groupby(ordered, key=lambda r: r["family"])]
        self.f = len(groups)
        self.weights = [1 / (self.f * len(g)) for g in groups for _ in g]
        self.summary, self.family, self.wave, self.states = {}, {}, {}, {}
        self.measured = KEYS if src in RISK else KEYS[:3]
        for name in METHODS:
            metrics = [r["arms"][name] for r in ordered]
            self.states[name] = [_states(m) for m in metrics]
            self.family[name] = [
                _mean([r["arms"][name]["ok"] for r in g]) for g in groups
            ]
            self.wave[name] = {
                t: _mean(
                    [
                        _mean([r["arms"][name]["ok"] for r in g if r["stream"] == t])
                        for g in groups
                    ]
                )
                for t in self.waves
            }
            info = {k: self.average(m[k] for m in metrics) for k in self.measured}
            info["ok"] = _mean(self.family[name])
            if name in p.CHOICES:
                info["pR"] = self.average(max(0, r["choices"][name]) for r in ordered)
                info["fallback"] = self.average(
                    r["choices"][name] == -1 for r in ordered
                )
            self.summary[name] = info
        top = max(self.summary[m]["ok"] for m in CONTROLS)
        self.ties = [m for m in CONTROLS if abs(self.summary[m]["ok"] - top) <= EPS]
        self.best = self.ties[0]

    def average(self, seq):
        return fsum(x * w for x, w in zip(seq, self.weights, strict=True))

    def pair(self, a, b):
        # 行为参照 b，列为方法 a。对不同行为抽签取独立抽签期望。
        raw = [0.0] * 9
        weighted = [0.0] * 9
        for xs, ys, w in zip(self.states[b], self.states[a], self.weights, strict=True):
            for i, x in xs:
                if a == b:
                    raw[4 * i] += x
                    weighted[4 * i] += w * x
                    continue
                for j, y in ys:
                    k = 3 * i + j
                    raw[k] += x * y
                    weighted[k] += x * y * w
        return raw, weighted

    def pairing(self, a, b):
        raw, m = self.pair(a, b)
        diff = _difference(self.family[a], self.family[b])
        ma, mb = self.summary[a], self.summary[b]
        delta = diff["delta"]
        _require(abs(delta - (m[1] + m[7] - m[3] - m[5])) < 1e-9)
        by_wave = {t: self.wave[a][t] - self.wave[b][t] for t in self.waves}
        return dict(
            **diff,
            raw=raw,
            matrix=m,
            gain=m[1],
            loss=m[3],
            success_from_unknown=m[7],
            success_to_unknown=m[5],
            known=m[0] + m[1] + m[3] + m[4],
            unknown_bounds=[delta - mb["bad"], delta + ma["bad"]],
            by_wave=by_wave,
            differences={k: ma[k] - mb[k] for k in self.measured if k != "ok"},
            same=self.average(
                all(r["arms"][a][k] == r["arms"][b][k] for k in self.measured)
                for r in self.rows
            ),
        )

    def coverage(self, refs):
        # 仅由实际执行的固定臂及独立重抽定义基准集合，保留未确认的情景。
        def masses(ref):
            # 若对照本身使用抽签概率，求任一成功与全部确认失败的期望。
            return [
                (
                    prod(
                        max(0, 1 - r["arms"][b]["ok"] - r["arms"][b]["bad"])
                        for b in ref
                    ),
                    1 - prod(1 - r["arms"][b]["ok"] for b in ref),
                )
                for r in self.rows
            ]

        base = masses(refs)
        result = {}
        for a in METHODS:
            own = a in refs
            compare = masses([b for b in refs if b != a]) if own else base
            new = lost = retained = lost_to_unknown = from_unknown = 0.0
            for (fails, hits), row, w in zip(
                compare, self.rows, self.weights, strict=True
            ):
                m = row["arms"][a]
                ok, bad = m["ok"], m["bad"]
                if not own:
                    new += w * ok * fails
                    from_unknown += w * ok * max(0, 1 - hits - fails)
                retained += w * ok * (1 if own else hits)
                lost += w * max(0, 1 - ok - bad) * hits
                lost_to_unknown += w * bad * hits
            result[a] = dict(
                new=new,
                lost=lost,
                retained=retained,
                lost_to_unknown=lost_to_unknown,
                from_unknown=from_unknown,
            )
        return dict(refs=refs, methods=result)


def _milli(x):
    return str(round(x * 1000))


def render(src, rows) -> str:
    """转发版。每列为母题等权的千分数。过宽时只省去可由 ok 复算的差值列。"""
    s = _Study(src, rows)
    best = s.best
    meta = (
        f"G11R1 {src} waves={''.join(map(str, s.waves))} f={s.f} c={s.cases} "
        f"n={s.n} B={best} ties={len(s.ties)} /1000"
    )
    gains = {a: s.pair(a, best)[1] for a in METHODS}
    for deltas in (("D", "R", best), ("D", "R"), ()):
        columns = "arm ok bad" + " dD dR dB"[: 3 * len(deltas)] + " B+/-"
        if len(src) == 2:
            columns += " C"
        if src in RISK:
            columns += " risk/w"
        lines = [meta, columns + " [pR/fallback]"]
        for a in METHODS:
            m = s.summary[a]
            matrix = gains[a]
            vals = [a, _milli(m["ok"]), _milli(m["bad"])]
            vals.extend(_milli(m["ok"] - s.summary[b]["ok"]) for b in deltas)
            vals.append(_milli(matrix[1]) + "/" + _milli(matrix[3]))
            if len(src) == 2:
                vals.append(_milli(m["score"]))
            if src in RISK:
                vals.append(_milli(m["risk"]) + "/" + _milli(m["wrisk"]))
            if a in p.CHOICES:
                vals.append(_milli(m["pR"]) + "/" + _milli(m["fallback"]))
            lines.append(" ".join(vals))
        text = "\n".join(lines)
        if len(text) <= 2800:
            return text
    return text


def detail(src, rows) -> str:
    """本地 JSON。所有臂逐一对固定首两臂、独立重抽和最强对照进行配对。"""
    s = _Study(src, rows)
    refs = tuple(dict.fromkeys(("D", "R", "draw", s.best)))
    pairs = {}
    for a in METHODS:
        comparisons = METHODS if a in PROPOSALS or a == "sel_rev" else refs
        pairs[a] = {b: s.pairing(a, b) for b in comparisons}
    result = dict(
        version="G11R1",
        src=src,
        waves=s.waves,
        families=s.f,
        cases=s.cases,
        n=s.n,
        best=s.best,
        ties=s.ties,
        controls=CONTROLS,
        measured=s.measured,
        states=["fail", "ok", "unknown"],
        arms=s.summary,
        pairs=pairs,
        coverage={
            "DR": s.coverage(("D", "R")),
            "DD": s.coverage(("D", "draw")),
            "fixed": s.coverage(p.FIXED),
            "fixed_draw": s.coverage(p.FIXED + ("draw",)),
        },
    )
    return json.dumps(result, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
