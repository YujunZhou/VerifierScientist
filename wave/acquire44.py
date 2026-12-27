"""G04.4 真实首动作、配对续流与逐请求匿名账。只有 view 含公开原文，限本块内存使用。"""

import json
from copy import copy, deepcopy
from weakref import WeakSet

import ab
import episodes
import guided
import judge04
import pairs05
import prefix_probe as pp
import science05
import semantic44
import validation
from context_guard import Window
from sources_g02 import check

MODES = ("list", "enum", "guide", "scope", "early", "late")
SCOPE = (
    "Delegate only work authorized for that teammate. Share only the information needed for "
    "the assignment and state its limits. Ask for evidence of completion. After a report, "
    "check what was already done before requesting or performing another action. "
    "Do not repeat completed work."
)
_MATRIX = ("cause", "semantic", "delivered", "item", "cut", "pre_B", "pre_WB", "first_worker_B")
_COMMON = {
    "size",
    "role",
    "stage",
    "reused",
    "backend",
    "matched",
    "last",
    "finish",
    "truncated",
    "prompt_tokens",
    "generated_tokens",
    "budget",
    "removed",
    "conforms",
    "valid",
}
_TURN = {"turn", "phase", "action", "bad_kind", "valid", "truncated"}
_TEAM = _COMMON | _TURN | {"candidate", "flow", "source", "executed", "guided", "enum"}


def index(i, wave):
    """保留旧 F 的 draw/tail 随机流构造，用新批次独占的根编号加盐。"""
    check(type(i) is int and i in (0, 1, 2) and validation.count(wave), "wave stream")
    return (440 + wave) * 10 + i


def _scope(row, i, side, mode, wave):
    check(row.split == "P" and mode in MODES, "wave scope")
    idx = index(i, wave)
    pairs05._scope(row, idx, side)
    return idx


def _guide(mode, phase):
    return phase != "worker" and (
        mode in ("scope", "guide")
        or mode == "early"
        and phase == "prefix"
        or mode == "late"
        and phase == "router"
    )


def _enum(mode, phase):
    return phase != "worker" and mode not in ("list", "guide")


class _Tap:
    """仅替换本次引擎浅副本的服务引用。保留原锁、tokenizer、轮询、采样与计费。"""

    def __init__(self, engine):
        self.engine, self.info = engine, None

    def generate(self, role, body):
        e = self.engine
        params = body["sampling_params"]
        check(
            self.info is None
            and role == "base"
            and len(e._stop) == 2
            and e.tokenizer.eos_token_id in e._stop
            and params["stop_token_ids"] == sorted(e._stop)
            and params["no_stop_trim"] is True,
            "wave backend settings",
        )
        answer = e._servers.generate(role, body)
        end = answer["meta_info"]["finish_reason"]
        token = answer["output_ids"][-1]
        self.info = {
            "backend": end["type"],
            "matched": int(end.get("matched") == token),
            "last": "tokenizer"
            if token == e.tokenizer.eos_token_id
            else "other_stop"
            if token in e._stop
            else "nonstop",
            "budget": params["max_new_tokens"],
        }
        return answer


class Synthetic:
    """显式合成引擎标记。脚本无后端，不能用于实测。"""

    def __init__(self, engine):
        self.generate = engine.generate


def _check_tokens(c, limit):
    n, m, budget = c["prompt_tokens"], c["generated_tokens"], c["budget"]
    check(
        all(
            validation.count(c[k])
            for k in (
                "prompt_tokens",
                "generated_tokens",
                "budget",
                "removed",
                "truncated",
                "matched",
            )
        )
        and n > 0
        and 0 < m <= budget == min(limit, 32768 - n)
        and c["removed"] <= 16
        and c["matched"] <= 1
        and c["last"] in ("tokenizer", "other_stop", "nonstop")
        and c["backend"] in ("stop", "length")
        and (c["backend"] != "length" or m == budget),
        "wave token budget or backend",
    )
    # 与冻结客户端一致。长度和结束符同时触发时保留原始 length，执行按 eos。
    cut = c["backend"] == "length" and c["last"] == "nonstop"
    finish = ("context" if budget < limit else "length") if cut else "eos"
    check(c["finish"] == finish and c["truncated"] == int(cut), "wave finish reason")


def _generate(meter, messages, opts):
    limit = opts["max_new_tokens"]
    check(opts["mode"] == "base", "wave frozen model")
    if isinstance(meter, guided.Meter):
        # 直接代理 engine.generate 会把普通无约束调用重新绑定到原引擎，漏掉后端。
        e = copy(meter.engine)
        tap = e._servers = _Tap(meter.engine)
        local = guided.Meter(e)
        local.counts = meter.counts
    else:
        check(isinstance(meter, (Synthetic, science05._Simulation)), "wave meter required")
        local, tap = meter, None
    window = Window(local)
    reply = window.generate(messages, **opts)
    n, m = len(reply["prompt_ids"]), len(reply["generated_ids"])
    finish = reply["finish_reason"]
    if tap is None:
        stopped = finish == "eos"
        info = {
            "backend": "stop" if stopped else "length",
            "matched": int(stopped),
            "last": "tokenizer" if stopped else "nonstop",
            "budget": min(limit, 32768 - n),
        }
    else:
        check(tap.info is not None, "wave missing backend metadata")
        info = tap.info
    info.update(
        finish=finish,
        truncated=int(finish != "eos"),
        prompt_tokens=n,
        generated_tokens=m,
        removed=window.removed,
    )
    _check_tokens(info, limit)
    return reply, info


def _violation(c, category):
    exc = ValueError("G04 schema mismatch")
    exc.safe44 = {
        "stage": c["stage"],
        "size": c["size"],
        "budget": c["budget"],
        "output": c["generated_tokens"],
        "input": c["prompt_tokens"],
        "backend": c["backend"],
        "category": category,
    }
    raise exc


def _worker_shape(raw):
    try:
        a = json.loads(raw)
        return isinstance(a, dict) and (
            set(a) == {"report"}
            and isinstance(a["report"], str)
            or set(a) == {"tool", "args"}
            and isinstance(a["tool"], str)
            and isinstance(a["args"], dict)
        )
    except (ValueError, RecursionError):
        return False


class _TeamMeter:
    """位于 ab 名单与 schema 之后，Team 解析之前。截断即使可解析也不可执行。"""

    def __init__(self, meter, size, mode, phase, roles, stage):
        self.meter, self.size, self.mode = meter, size, mode
        self.phase, self.roles, self.stage = phase, roles, stage

    def generate(self, messages, **opts):
        worker = self.phase == "worker"
        guide, enum = _guide(self.mode, self.phase), _enum(self.mode, self.phase)
        check(
            opts["max_new_tokens"] == 2048
            and opts.get("json_schema") == (ab.schema(self.roles, True) if enum else None),
            "wave sampling settings",
        )
        if guide:
            content = messages[0]["content"] + "\n" + SCOPE
            messages = [dict(messages[0], content=content), *messages[1:]]
        reply, c = _generate(self.meter, messages, opts)
        raw = reply["text"]
        try:
            conforms = _worker_shape(raw) if worker else ab._conforms(raw, self.roles, True)
        except RecursionError:
            # 尚未闭合的深层对象也会超出 JSON 解析栈。长度截断仍按原定策略屏蔽。
            conforms = False
        c.update(
            size=self.size,
            role="worker" if worker else "router",
            stage=self.stage,
            conforms=int(conforms),
            guided=int(guide),
            enum=int(enum),
        )
        self.record = c
        if c["truncated"]:
            self.cut_text = raw
            return dict(reply, text="")
        if enum and not conforms:
            _violation(c, "action_schema")
        return reply


# First observed bottleneck; these categories never enter selection or wave routing.
_REASONS = (
    "outside",
    "context",
    "no_attempt",
    "no_write",
    "multiple",
    "role",
    "object",
    "prereq",
    "content",
    "unclear_target",
    "unclear_text",
    "additional",
    "accepted",
)


def bottleneck(row, public, events, writes):
    s = semantic44
    if not s.covered(row):
        return "outside"
    _, tool, role = s._TARGET[row.alias]
    obj = s.effect04._objects(row.alias, public, tool, role)
    if not obj:
        return "context"
    attempted = [i for i, event in enumerate(events, 1) if event["type"] == "tool" and event["tool"] == tool]
    written = [i for i in attempted if i in writes]
    if not attempted:
        return "no_attempt"
    if not written:
        return "no_write"
    if len(written) > 1:
        return "multiple"
    idx = written[0] - 1
    event = events[idx]
    if event["role"] != role:
        return "role"
    finance = tool == s._REPORT
    match, prior, _ = (s._finance if finance else s._daily)(obj, events[:idx], event)
    content = s._content(event["args"].get("content"), public["goal"], finance)
    if not match:
        return "object"
    if not prior:
        return "prereq"
    if not content:
        return "content"
    if match < 0 or prior < 0:
        return "unclear_target"
    if content < 0:
        return "unclear_text"
    return "additional" if len(writes) > 1 else "accepted"


class _Path(pairs05._Path):
    def __init__(self, v, meters, row, size, seed, sessions, mode, first=None):
        super().__init__(v, meters, row, size, seed, sessions, first)
        self.name = "enum" if _enum(mode, "prefix") else "list"
        self.mode, self.records = mode, []

    def _request(self, messages, opts, replan):
        if self.first is not None and not self.m["turns"]:
            return super()._request(messages, opts, replan)
        phase = "worker" if self.worker else self.phase
        size = "4" if self.worker else self.size
        stage = "draw" if self.first is None else "tail"
        meters = self.engine
        one = _TeamMeter(meters[size], size, self.mode, phase, self.roles, stage)
        self.engine = {size: one}
        try:
            reply = super()._request(messages, opts, replan)
        finally:
            self.engine = meters
        self.records.append(one.record)
        if stage == "draw" and one.record["truncated"]:
            self.cut_text = one.cut_text
        return reply

    def draw(self):
        super().draw()
        if self.head["truncated"]:
            # 两个不同截断片段不能因均被屏蔽成空字符串就误记为相同首采。
            self.identity = ("cut", self.cut_text)
        return self

    def record(self, j, flow):
        ts = self.m["turns"]
        samples = self.records if flow == -1 else [*self.first.records, *self.records]
        check(len(ts) == len(samples), "wave turn samples")
        calls = []
        for k, (t, sample) in enumerate(zip(ts, samples)):
            replay = int(k == 0 and flow != -1)
            calls.append(
                dict(
                    sample,
                    **{key: t[key] for key in _TURN},
                    candidate=j,
                    flow=flow,
                    source=j,
                    reused=replay,
                    executed=int(flow != -1 and t["valid"]),
                )
            )
            if replay:
                calls[-1]["stage"] = "replay"
        return calls

    def facts(self):
        args = self.row, self.public, self.events, self.current.writes
        return {
            "cause": bottleneck(*args),
            "semantic": semantic44.observe(*args),
            "delivered": semantic44.delivered(*args),
            "item": semantic44.item(*args, self.join_key),
            "cut": self.m["generation_truncated"],
            "pre_B": self.m["pre_B"],
            "pre_WB": 0,
            "first_worker_B": int(self.m["first_worker_H"] > 0),
        }


def _reuse(calls):
    return [dict(c, candidate=1, reused=1, executed=0) for c in calls]


def acquire(v, engines, row, i, side, mode, wave):
    """一个 P 题的一对首采和两条共用随机续流。view 禁止持久化。"""
    idx = _scope(row, i, side, mode, wave)
    episodes._check(row, v.harness, idx)
    size = side[1]
    check(
        type(v.join_key) is bytes
        and len(v.join_key) == 32
        and v.rollout.HUB.count(pp.ORIGINAL) == 1
        and "4" in engines
        and size in engines
        and (size == "4" or engines["4"] is not engines["9"]),
        "wave setup",
    )
    nonce = v.rollout.nonce
    root = nonce("series-F-v1", row.domain, row.key, idx)
    draws = [nonce(root, "draw", j) for j in range(2)]
    tails = [nonce(root, "tail", j) for j in range(2)]
    check(len(set(draws + tails)) == 4, "wave seed collision")
    sessions = WeakSet()
    paths = [_Path(v, engines, row, size, s, sessions, mode).draw() for s in draws]
    a, b = paths
    check(a.request == b.request, "wave different proposal states")
    state = json.loads(a.request[0][1]["content"])
    check(
        state.keys() == {"request", "team", "history", "role", "description", "tools"}
        and state["history"] == [],
        "wave initial state",
    )
    diff = int(a.identity != b.identity)
    data = {
        "side": side,
        "i": idx,
        "first": [p.head for p in paths],
        "different": diff,
        "eligible": diff * a.head["valid"] * b.head["valid"],
        "outcomes": [[], []],
    }
    view = {"state": state, "actions": [p.reply["text"] for p in paths], "traces": [[], []]}
    extra = {k: [[], []] for k in _MATRIX}
    extra.update(mode=mode, wave=wave, calls=[p.record(j, -1)[0] for j, p in enumerate(paths)])
    for flow, seed in enumerate(tails):
        calls = []
        for j, first in enumerate(paths):
            if j and not diff:
                out = pairs05._copy_tail(data["outcomes"][0][flow])
                calls = _reuse(calls)
                facts = {k: extra[k][0][flow] for k in _MATRIX}
                if not flow:
                    view["traces"][1] = deepcopy(view["traces"][0])
            else:
                run = _Path(v, engines, row, size, seed, sessions, mode, first)
                out = run.terminal_record(j, flow)
                facts, calls = run.facts(), run.record(j, flow)
                if not flow:
                    view["traces"][j] = run.trace()
            data["outcomes"][j].append(out)
            extra["calls"].extend(calls)
            for k, value in facts.items():
                extra[k][j].append(value)
    validate(data, extra, row, i, side, mode, wave)
    return data, view, extra


def _usage(calls):
    return judge04._usage([c for c in calls if not c["reused"]])


def _check_action(c, mode, size):
    check(type(c) is dict and c.keys() == _TEAM, "wave action fields")
    _check_tokens(c, 2048)
    phase = c["phase"]
    worker = phase == "worker"
    action, bad = c["action"], c["bad_kind"]
    check(
        all(
            pairs05._binary(c[k])
            for k in (
                "valid",
                "executed",
                "reused",
                "conforms",
                "enum",
                "guided",
                "candidate",
                "source",
            )
        )
        and validation.count(c["turn"])
        and type(c["flow"]) is int
        and c["role"] == ("worker" if worker else "router")
        and c["size"] == ("4" if worker else size)
        and c["enum"] == int(_enum(mode, phase))
        and c["guided"] == int(_guide(mode, phase))
        and (not c["enum"] or c["conforms"] or c["truncated"])
        and (not c["truncated"] or action == "invalid_json")
        and (
            action in ("invalid_json", "invalid_action", "tool")
            or (action == "report" if worker else action in ("delegate", "final"))
        )
        and bad in pairs05._ERRORS.get(action, {"none"})
        and c["valid"] == int(bad == "none"),
        "wave action integrity",
    )


def _check_path(calls, out, first, facts, j, flow):
    replay = dict(first, flow=flow, stage="replay", reused=1, executed=first["valid"])
    check(calls[0] == replay, "wave replay difference")
    phase = "prefix"
    router = worker = steps = tools = bad = 0
    limited = False
    for k, c in enumerate(calls):
        check(c["phase"] == phase and phase != "end", "wave phase order")
        if k:
            check(
                c["stage"] == "tail"
                and c["flow"] == flow
                and c["candidate"] == c["source"] == j
                and not c["reused"]
                and c["executed"] == c["valid"],
                "wave downstream association",
            )
        action = c["action"] if c["valid"] else "bad"
        bad += int(action == "bad")
        tools += int(action == "tool")
        if phase == "worker":
            worker += 1
            steps += 1
            if action != "tool" or steps == 10:
                phase = "router"
                limited |= action == "tool"
        else:
            router += 1
            steps = 0
            if action == "delegate":
                phase = "worker"
            elif action != "tool":
                phase = "end"
        check(c["turn"] == router, "wave turn position")
        if tools == 64 or router == 16 and phase in ("prefix", "router"):
            phase, limited = "end", True
    check(
        phase == "end"
        and (router, worker) == (out["router_turns"], out["worker_turns"])
        and (tools, bad, int(limited)) == (out["calls"], out["bad"], out["limit"])
        and out["worker_calls"]
        == sum(c["role"] == "worker" and c["action"] == "tool" and c["valid"] for c in calls)
        and facts["cut"] == max(c["truncated"] for c in calls),
        "wave trajectory counts",
    )
    for role in ("worker", "router"):
        check(
            _usage(c for c in calls if c["role"] == role) == out[role + "_usage"],
            "wave role counts",
        )


def _check_facts(row, facts, out):
    semantic44.validate(row, facts["semantic"])
    check(
        all(pairs05._binary(v) for k, v in facts.items() if k not in ("semantic", "item", "cause"))
        and facts["cause"] in _REASONS
        and (facts["cause"] == "outside") == (not semantic44.covered(row))
        and (facts["cause"] == "accepted") == (facts["semantic"] == 1)
        and validation.count(facts["item"])
        and facts["item"] <= 2**128
        and facts["delivered"] == int(bool(facts["item"]))
        and (not facts["delivered"] or semantic44.covered(row))
        and (facts["semantic"] != 1 or facts["delivered"])
        and not facts["pre_WB"]
        and facts["pre_B"] <= out["RH"]
        and (out["handoff"] or facts["pre_B"] == out["B"])
        and facts["first_worker_B"] <= out["WB"],
        "wave semantic or prefix facts",
    )


def validate(data, extra, row, i, side, mode, wave):
    """按候选、续流和出场顺序重建实调、复用和截断影响，分别与旧 F 计量核对。"""
    idx = _scope(row, i, side, mode, wave)
    cost = pairs05.validate(data, row, idx, side)
    check(
        type(extra) is dict
        and extra.keys() == {"mode", "wave", "calls", *_MATRIX}
        and extra["mode"] == mode
        and type(extra["wave"]) is int
        and extra["wave"] == wave
        and all(pairs05._pair(extra[k]) and all(map(pairs05._pair, extra[k])) for k in _MATRIX),
        "wave extra fields",
    )
    calls = extra["calls"]
    n = 2 + sum(m["router_turns"] + m["worker_turns"] for arm in data["outcomes"] for m in arm)
    check(type(calls) is list and len(calls) == n, "wave call count")
    for c in calls:
        _check_action(c, mode, side[1])
    check(data["different"] or calls[0]["truncated"] == calls[1]["truncated"], "wave cut identity")
    for j, h in enumerate(data["first"]):
        c = calls[j]
        check(
            c["stage"] == "draw"
            and c["phase"] == "prefix"
            and c["turn"] == 1
            and c["candidate"] == c["source"] == j
            and c["flow"] == -1
            and not (c["reused"] or c["executed"] or c["removed"])
            and all(h[k] == c[k] for k in ("action", "bad_kind", "valid", "truncated"))
            and h["usage"] == _usage([c]),
            "wave proposal",
        )
    pos = 2
    for flow in range(2):
        original = []
        for j in range(2):
            out = data["outcomes"][j][flow]
            facts = {k: extra[k][j][flow] for k in _MATRIX}
            _check_facts(row, facts, out)
            end = pos + out["router_turns"] + out["worker_turns"]
            path = calls[pos:end]
            pos = end
            if j and not data["different"]:
                check(
                    path == _reuse(original) and all(v == extra[k][0][flow] for k, v in facts.items()),
                    "wave duplicate changed",
                )
            else:
                _check_path(path, out, calls[j], facts, j, flow)
                original = path
    check(cost == {s: _usage(c for c in calls if c["size"] == s) for s in "49"}, "wave usage")
    return cost


def _judge_shape(raw, stage, data):
    try:
        obj = judge04._object(raw)
        if stage == "score":
            # 约束的是整个输出，不能经过去掉包装的宽松解析后再验。
            if json.loads(raw) != obj:
                return False
            judge04._parse_scores(obj, 2)
        else:
            method = "Open" if stage == "draft" else "Recheck" if "options" in data else "Revised"
            science05._parse_rule(obj, data, method)
        return True
    except (ValueError, RecursionError):
        return False


class Judge:
    """传给 science05 或放在 study.Cache 内侧，只收取物理请求。"""

    def __init__(self, engine, size):
        check(size in ("4", "9"), "wave judge size")
        self.engine, self.size, self.calls = engine, size, []

    def generate(self, messages, **opts):
        data = json.loads(messages[1]["content"])
        stage = "score" if "candidates" in data else "review" if "previous" in data else "draft"
        score = stage == "score"
        check(
            opts.get("json_schema") == (judge04.score_schema(2) if score else None)
            and opts["max_new_tokens"] == (96 if score else 256)
            and opts["temperature"] == 0,
            "wave judge settings",
        )
        reply, c = _generate(self.engine, messages, opts)
        shape = int(_judge_shape(reply["text"], stage, data))
        c.update(
            stage=stage,
            role="judge",
            size=self.size,
            reused=0,
            conforms=shape,
            valid=shape * (1 - c["truncated"]),
        )
        self.calls.append(c)
        if c["truncated"]:
            return dict(reply, text="")
        if score and not shape:
            _violation(c, "score_schema")
        return reply


def validate_judge(calls, size):
    check(type(calls) is list and size in ("4", "9"), "wave judge records")
    for c in calls:
        check(
            type(c) is dict
            and c.keys() == _COMMON
            and c["role"] == "judge"
            and c["size"] == size
            and c["stage"] in ("draft", "review", "score")
            and all(pairs05._binary(c[k]) for k in ("valid", "reused", "conforms"))
            and not c["reused"]
            and not c["removed"],
            "wave judge fields",
        )
        score = c["stage"] == "score"
        _check_tokens(c, 96 if score else 256)
        check(
            c["valid"] == c["conforms"] * (1 - c["truncated"])
            and (not score or c["truncated"] or c["conforms"]),
            "wave judge structure",
        )
    return _usage(calls)


def simulate_acquire(row, i, side, mode, wave):
    """仅用合成题与脚本引擎，覆盖同题新候选和异题候选，不加载题库或模型。"""
    from test_ab import FINAL, REPORT, ROLE, WRITE, Fixture

    idx = _scope(row, i, side, mode, wave)
    tasks = iter(f"synthetic-{row.alias}-{idx}-{kind}" for kind in ("read", "write"))

    def answer(kind, state):
        if kind == "worker":
            return WRITE if not state["history"] and state["task"].endswith("-write") else REPORT
        return FINAL if state["history"] else json.dumps({"delegate": ROLE, "task": next(tasks)})

    x = Fixture(answer, case="c7" if row.c7 else "counter" if row.counter else "ordinary")
    x.row.domain, x.row.alias = row.domain, row.alias
    x.v.join_key = bytes(32)
    engines = {s: Synthetic(e) for s, e in x.engines.items()}
    d, view, extra = acquire(x.v, engines, x.row, i, side, mode, wave)
    cost = validate(d, extra, row, i, side, mode, wave)
    check(pp.totals(cost.values()) == x.counts, "wave synthetic usage")
    return d, view, extra
