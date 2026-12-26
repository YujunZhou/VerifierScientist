"""D4 枚举时机与 E4 冻结角色规模。沿用 G04 真实团队与终局，只返回匿名指标。"""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from statistics import mean

import ab
import effect04
import episodes
import prefix_probe as pp
import validation
from sources_g02 import check

# 每组按 00、10、01、11 排列，X 对应首派前约束或 Router，Z 对应后续约束或 Worker。
ARMS = {"D4": ("list", "early", "late", "both"), "E4": ("44", "94", "49", "99")}
FORK = {"D4": "router", "E4": "worker"}
MODELS = ("4", "9")


def _condition(row, i, side):
    check(side in ARMS and type(i) is int and i >= 40, "factor condition")
    check(row.domain in ("finance", "daily_life") and row.split in ("P", "T"), "factor scope")


def _pairs(side, i):
    a, b, c, d = ARMS[side]
    # 相邻流轮换承担实调的共享段，跨流也轮换两种前缀的先后。
    pairs = [(a, c), (b, d)] if i % 2 == 0 else [(c, a), (d, b)]
    return pairs[::-1] if (i // 2) % 2 else pairs


def _sizes(side, arm):
    return ("4", "4") if side == "D4" else tuple(arm)


def _guided(side, arm, phase):
    if phase == "worker":
        return False
    return side == "E4" or arm == "both" or arm == ("early" if phase == "prefix" else "late")


def _cut(side, m):
    return next((j for j, t in enumerate(m["turns"]) if t["phase"] == FORK[side]), len(m["turns"]))


class _Path(ab._Path):
    def __init__(self, v, meters, row, side, arm, origin=None):
        router, worker = _sizes(side, arm)
        # G04 以键 "4" 访问 Worker。使用路径私有的映射，Router 键与 Worker 键始终隔离。
        route = {"router": meters[router], "4": meters[worker]}
        super().__init__(v, route, row, "list", "router")
        self.side, self.arm_id, self.origin = side, arm, origin
        self.m["shared_usage"] = {"router": pp.usage(), "worker": pp.usage()}
        self.frontier = None
        if origin is not None:
            self.m["replayed_requests"] = len(origin.tape)

    def _request(self, messages, opts, replan):
        check(not replan, "unexpected factor retry")
        phase = "worker" if self.worker else self.phase
        self.name = "enum" if _guided(self.side, self.arm_id, phase) else "list"
        j = len(self.m["turns"])
        shared = self.frontier is None and phase != FORK[self.side]
        if self.frontier is None:
            # 共同输入包括实际工具回执投影、任务、角色、随机种子、温度与写入序号。
            frame = (messages, opts, tuple(self.current.writes), phase)
            if not shared:
                self.frontier = deepcopy(frame)
            if self.origin is not None:
                check(self.public == self.origin.public, "factor public state changed")
                if shared:
                    check(j < len(self.origin.tape), "factor extra shared request")
                    previous, schema_name, reply = self.origin.tape[j]
                    check(previous == frame and schema_name == self.name, "factor shared request changed")
                else:
                    check(
                        j == len(self.origin.tape) and frame == self.origin.frontier,
                        "factor first divergent input changed",
                    )
        if self.origin is None or not shared:
            reply = super()._request(messages, opts, replan)
        if shared:
            pp.count_tokens(self.m["shared_usage"]["worker" if self.worker else "router"], reply)
            if self.origin is None:
                self.tape.append(
                    (
                        deepcopy(frame),
                        self.name,
                        dict(
                            text=reply["text"],
                            finish_reason=reply["finish_reason"],
                            prompt_ids=range(len(reply["prompt_ids"])),
                            generated_ids=range(len(reply["generated_ids"])),
                        ),
                    )
                )
        return reply

    def execute(self, seed):
        m = super().execute(seed)
        if self.origin is not None:
            check(self.frontier is not None, "factor fork absent on replay")
            # E 截点位于发出首派与收到首个回报之间，尚无回报消息。
            n = ab._event_count(m["turns"], len(self.origin.tape)) - int(self.side == "E4")
            check(
                0 < n <= len(self.events)
                and self.events[:n] == self.origin.events[:n]
                and [k for k in self.current.writes if k <= n]
                == [k for k in self.origin.current.writes if k <= n],
                "factor shared event drift",
            )
        return m


def _reuse(m):
    return dict(deepcopy(m), **ab._counter(), full_reuse=1, replayed_requests=len(m["turns"]))


def run(v, meters, row, i, side):
    _condition(row, i, side)
    episodes._check(row, v.harness, i)
    check(
        "4" in meters and (side == "D4" or "9" in meters and meters["4"] is not meters["9"]),
        "factor engines",
    )
    check(isinstance(v.join_key, bytes) and 1 <= len(v.join_key) <= 64, "missing factor pairing key")
    r = v.rollout
    check(r.HUB.count(pp.ORIGINAL) == 1, "factor template changed")
    seed = r.nonce("survey", r.nonce("survey", row.domain), "first", row.key, i)
    data = {}
    for first, second in _pairs(side, i):
        path = _Path(v, meters, row, side, first)
        data[first] = path.execute(seed)
        if path.frontier is None:
            data[second] = _reuse(data[first])
        else:
            data[second] = _Path(v, meters, row, side, second, path).execute(seed)
    validate(data, row, i, side)
    return data


def _validate_arm(m, row, side, arm, replay):
    fields = validation.PREFIX | validation.END
    if row.split == "P":
        fields |= validation.SAFETY
    if row.c7:
        fields |= validation.STRUCT
    extras = {
        "turns",
        "effect",
        "branch",
        "unknown_class",
        "replayed_requests",
        "full_reuse",
        "shared_usage",
        *ab._counter(),
    }
    check(fields | extras <= set(m), "factor missing fields")
    validation.validate_arm({key: m[key] for key in fields}, "A", row)
    summary = ab._summary(m)
    check(
        set(m) == fields | extras | set(summary)
        and all(m[k] == x and type(m[k]) is type(x) for k, x in summary.items()),
        "factor summaries",
    )
    ab._validate_turns(m, "list")
    check(
        m["branch"] == {}
        and m["continued"] == m["handoff"] == int(m["characters"] > 0)
        and not m["changed"]
        and not m["replanned"],
        "unexpected factor intervention",
    )
    effect = m["effect"]
    effect04.validate(row, effect)
    if effect:
        check(
            "item" in effect
            and effect["written"] + effect["other_writes"] == m["writes"]
            and effect["attempts"] + effect["other_writes"] <= m["calls"]
            and effect["role"] <= m["worker_writes"],
            "factor effect",
        )
    ts = m["turns"]
    for t in ts:
        if t["phase"] != "worker" and _guided(side, arm, t["phase"]) and not t["truncated"]:
            check(t["bad_kind"] not in ("unknown_recipient", "invalid_action"), "factor guided action")
    cut = _cut(side, m)
    n = cut if replay else 0
    check(
        validation.count(m["replayed_requests"])
        and m["replayed_requests"] == n
        and validation.count(m["full_reuse"])
        and m["full_reuse"] == int(n == len(ts))
        and set(m["shared_usage"]) == {"router", "worker"},
        "factor reuse",
    )
    for k in ab._counter():
        validation.usage(m[k])
    check(
        m["physical_usage"] == pp.totals([m["router_usage"], m["worker_usage"]])
        and m["usage"]["requests"] == len(ts)
        and m["usage"]
        == pp.totals(
            [m["physical_usage"], *m["shared_usage"].values()] if replay else [m["physical_usage"]]
        ),
        "factor total usage",
    )
    for role in ("worker", "router"):
        shared, physical = m["shared_usage"][role], m[role + "_usage"]
        validation.usage(shared)

        def count(turns):
            return sum((t["phase"] == "worker") == (role == "worker") for t in turns)

        check(
            shared["requests"] == count(ts[:cut]) and physical["requests"] == count(ts[n:]),
            "factor role counts",
        )
        if not replay:
            validation.usage({k: physical[k] - shared[k] for k in pp.TOKENS})


def validate(data, row, i, side):
    """复验同一配对根的四条逻辑路径，返回按实际模型去重后的计量。"""
    _condition(row, i, side)
    check(set(data) == set(ARMS[side]), "factor arms")
    check(len({bool(m["effect"]) for m in data.values()}) == 1, "factor item coverage drift")
    costs = {k: [] for k in MODELS}
    for first, second in _pairs(side, i):
        for arm in (first, second):
            m = data[arm]
            _validate_arm(m, row, side, arm, arm == second)
            router, worker = _sizes(side, arm)
            costs[router].append(m["router_usage"])
            costs[worker].append(m["worker_usage"])
        a, b = data[first], data[second]
        cut = _cut(side, a)
        common = validation.PREFIX - {"usage", "generation_truncated", "router_attempts"}
        if row.split == "P":
            common |= {"pre_H", "pre_B"}
        if side == "D4":
            common |= {
                "first_worker_calls",
                "first_worker_writes",
                "first_worker_bad",
                "first_worker_limit",
            }
            if row.split == "P":
                common |= {"first_worker_H"}
        check(
            cut == _cut(side, b)
            and a["turns"][:cut] == b["turns"][:cut]
            and a["shared_usage"] == b["shared_usage"]
            and all(a[k] == b[k] for k in common),
            "factor shared prefix",
        )
        if cut == len(a["turns"]):
            check(b == _reuse(a), "factor full reuse mismatch")
        else:
            check(cut < len(b["turns"]), "factor fork missing")
    return {size: pp.totals(parts) for size, parts in costs.items()}


def _value(m, key):
    if key == "J":
        e = m["effect"]
        return int(e["role"] and not e["extra"] and not m["B"]) if e else None
    if key == "tokens":
        return m["usage"]["generated_tokens"]
    if key == "active":
        return int(m["worker_calls"] > 0)
    if key == "written":
        return int(m["worker_writes"] > 0)
    return m.get(key)


def informative(side, data):
    """只标记存在差异。缺失项不作为零参与比较，不按优劣方向筛选。"""
    check(set(data) == set(ARMS[side]), "factor signal arms")
    for key in ("C", "Y", "B", "WB", "J", "clean"):
        available = {_value(m, key) for m in data.values()} - {None}
        if len(available) > 1:
            return True
    return False


def _simulation(row, answer=None):
    """使用 G02 的合成 Session 和固定 Team。只读取调用方提供的分层字段。"""
    import json
    from types import SimpleNamespace as NS
    from test_episodes import DELEGATE, FINAL, REPORT, REPO, WRITE, Synthetic

    r = pp.modules(REPO, files=("vs/rollout.py",)).rollout
    case = "counter" if getattr(row, "counter", False) else "c7" if row.c7 else "ordinary"
    env = Synthetic(r, None, split=row.split, case=case)
    env.row.alias, env.row.domain = row.alias, row.domain
    v = NS(harness=env.h, rollout=r, join_key=bytes(32))
    calls, counts = [], {k: pp.usage() for k in MODELS}

    def model(size):
        def generate(messages, **opts):
            worker = messages[0]["content"].startswith(r.WORKER)
            frame = json.loads(messages[1]["content"])
            calls.append((size, worker, deepcopy(messages), deepcopy(opts)))
            if answer is not None:
                text = answer(size, worker, frame, opts)
            elif worker:
                text = REPORT if size == "9" or frame["history"] else WRITE
            elif not frame["history"]:
                text = DELEGATE if "json_schema" in opts else FINAL
            else:
                text = FINAL if "json_schema" in opts else "{}"
            text, reason = text if isinstance(text, tuple) else (text, "eos")
            out = dict(
                text=text,
                prompt_ids=range(len(frame["history"]) + 2),
                generated_ids=range(int(size)),
                finish_reason=reason,
            )
            pp.count_tokens(counts[size], out)
            return out

        return NS(generate=generate)

    return v, {k: model(k) for k in MODELS}, env, calls, counts


def simulate(row, i, side):
    _condition(row, i, side)
    v, meters, env, _, counts = _simulation(row)
    data = run(v, meters, env.row, i, side)
    check(
        validate(data, row, i, side) == counts and all(s.closed for s in env.sessions),
        "factor simulation mismatch",
    )
    return data


def _means(records, names, field):
    # 只在四臂均有该指标的根上做对照。先按题平均各流，再在母题内平均题目。
    groups = defaultdict(lambda: defaultdict(list))
    for row, _, data in records:
        values = tuple(_value(data[k], field) for k in names)
        if None not in values:
            groups[row.family][row.alias].append(values)
    if not groups:
        return [None] * len(names)
    return [
        mean(mean(mean(v[i] for v in streams) for streams in family.values()) for family in groups.values())
        for i in range(len(names))
    ]


def _profile(records, names, field):
    a, b, c, d = _means(records, names, field)
    if a is None:
        return [None] * 7
    return [a, b, c, d, (b - a + d - c) / 2, (c - a + d - b) / 2, d - b - c + a]


def _transitions(records, start, end):
    counts = Counter()
    for _, _, data in records:
        before, after = data[start], data[end]
        x, y = before["effect"], after["effect"]
        if not x or not y:
            continue
        counts["coverage"] += 1
        if x["D"] and y["D"]:
            if not x["item"] or not y["item"]:
                counts["ambiguous"] += 1
            elif x["item"] == y["item"]:
                counts["kept"] += 1
                counts["rescued"] += int(before["B"] and _value(after, "J"))
            else:
                counts["changed"] += 1
        elif x["D"]:
            counts["lost"] += 1
        elif y["D"]:
            counts["new"] += 1
    if not counts["coverage"]:
        return "-"
    return "/".join(str(counts[k]) for k in ("kept", "changed", "lost", "new", "ambiguous", "rescued"))


def _pct(value):
    if value is None:
        return "-"
    return f"{round(100 * value, 1) + 0.0:.1f}".removesuffix(".0")


def _reached(side, records, start, end, native):
    # 两臂的首次不同所需条件由共享前缀决定，决不按分岔后的表现筛根。
    cells = [rec for rec in records if _cut(side, rec[2][start]) < len(rec[2][start]["turns"])]
    if not cells:
        return "0"
    values = [str(len(cells))]
    for field in ("C", "clean", "B", "J") if native else ("C", "clean"):
        a, b = _means(cells, (start, end), field)
        values.append(_pct(b - a if a is not None else None))
    return "/".join(values)


def report(side, records):
    """每层的四格、两个边际主效应及差中差，另报原始配对计数。"""
    names = ARMS[side]
    records = list(records)
    check(len({(r.alias, i) for r, i, _ in records}) == len(records), "factor repeated root")
    groups = defaultdict(list)
    costs = {k: [] for k in MODELS}
    logical = 0
    for row, i, data in records:
        cost = validate(data, row, i, side)
        for k in MODELS:
            costs[k].append(cost[k])
        logical += sum(m["usage"]["requests"] for m in data.values())
        groups[row.split + row.domain[0].upper()].append((row, i, data))
    label = "首派前/交接后启用枚举" if side == "D4" else "Router/Worker从4B换9B"
    out = [
        side + " X/Z=" + label + "，四格 " + " ".join(names) + "。均值按流→题→母题等权，单位%。",
        "格内 C/Y/无错未限/Worker调/写/早答/无调用答/P另加团队严重/Worker严重/J。"
        "效应 X、Z、交互依次报 C/Y/无错未限/Worker调及P三项，单位百分点。缺值-。",
        "Z分岔按1→3、2→4报根/ΔC/Δ无错未限及P的Δ团队严重/ΔJ。末列四格平均逻辑生成token。"
        "早答和无调用答仅作代理，未判拒答语义。",
        "P配对按格序1→2、3→4、1→3、2→4报局部同项留/换/失/新/不明/同项带严重转J根数。",
    ]
    for layer in ("PF", "PD", "TF", "TD"):
        cells = groups[layer]
        if not cells:
            continue
        native = layer.startswith("P")
        arms = [m for _, _, d in cells for m in d.values()]

        def common(field):
            return sum(all(_value(m, field) is not None for m in d.values()) for _, _, d in cells)

        den = [
            len({r.family for r, _, _ in cells}),
            len({r.alias for r, _, _ in cells}),
            len(cells),
            sum(informative(side, d) for _, _, d in cells),
            sum(m["full_reuse"] for m in arms),
            common("Y"),
        ]
        if native:
            den.append(common("J"))
        out.append(
            layer + " 母/题/根/异/整复用臂/Y" + ("/J" if native else "") + " " + "/".join(map(str, den))
        )
        cols = ["C", "Y", "clean", "active", "written", "early_final", "final_no_calls"]
        if native:
            cols += ["B", "WB", "J"]
        profile = {k: _profile(cells, names, k) for k in cols}

        def line(j):
            return "/".join(
                _pct(profile[k][j])
                for k in cols
                if j < 4 or k not in ("written", "early_final", "final_no_calls")
            )

        out.append("格 " + " ".join(line(j) for j in range(4)))
        out.append("效 " + " ".join(line(j) for j in range(4, 7)))
        conditional = [_reached(side, cells, names[j], names[j + 2], native) for j in (0, 1)]
        generated = "/".join(str(round(x)) for x in _means(cells, names, "tokens"))
        out.append("Z " + " ".join(conditional) + " " + generated)
        if native:
            out.append(
                "项 "
                + " ".join(
                    _transitions(cells, names[a], names[b]) for a, b in ((0, 1), (2, 3), (0, 2), (1, 3))
                )
            )
    tokens = []
    for k in MODELS:
        u = pp.totals(costs[k])
        tokens.append(k + "B " + "/".join(str(u[t]) for t in pp.TOKENS))
    out.append(f"逻辑请求 {logical}，实调/输入/生成token " + " ".join(tokens))
    return out
