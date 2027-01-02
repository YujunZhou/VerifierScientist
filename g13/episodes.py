"""G11 同档团队的逐轮观察。训练端只接收 Router 动作对应的记录。"""

from functools import lru_cache
from hashlib import sha256
import json
from types import SimpleNamespace

from g07 import episode, world
from g08 import tasks as g08
from g10 import uci, worlds
from g10.programs import Ask
from g11 import panel
from parallel7 import native
from vs import rollout
from vs.rollout import dump, nonce


def _feedback(src, user):
    """只投影下一次 Router 调用已经收到的新回执，不从判据或 Worker 私有事件取值。"""
    if src in worlds.DOMAINS:
        history, _ = json.JSONDecoder().raw_decode(user.rsplit("\nTool log ", 1)[1])
        return worlds._json(history[-1]["result"])
    if src == "U":
        _, marker, feedback = user.partition("\nOfficial lookup: ")
        if not marker:
            raise ValueError("G13 missing lookup")
        return marker.lstrip() + feedback.removesuffix(" Now delegate.")
    state = json.loads(user)
    last = state["history"][-1]
    if last["type"] == "tool" and last["role"] == state["role"]:
        return last["result"]
    if last["type"] == "message" and last["to"] == state["role"]:
        return last["text"]
    raise ValueError("G13 unexpected Router observation")


class _Trace:
    """每次 run 新建。以协议的固定角色提示分派，拒绝未知或矛盾的请求。"""

    def __init__(self, src, router, worker):
        self.src, self.router, self.worker = src, router, worker
        self.turns = []

    def generate(self, messages, **opts):
        system, user = (m["content"] for m in messages)
        if self.src in worlds.DOMAINS:
            is_router = system.startswith(worlds.ROUTER + "\n")
            is_worker = system.startswith(worlds.WORKER + "\n")
        elif self.src == "U":
            is_router, is_worker = system.startswith(uci.SYSTEM), system == uci.ANALYST
        else:
            state = json.loads(user)
            is_router = system.startswith(rollout.HUB + "\n") and "request" in state
            is_worker = system.startswith(rollout.WORKER + "\n") and "task" in state
            if is_router != ("request" in state) or is_worker != ("task" in state):
                raise ValueError("G13 mismatched Team role")
        if is_router == is_worker or (is_worker and not self.turns):
            raise ValueError("G13 invalid actor")
        if is_worker:
            return self.worker(messages, **opts)
        if self.turns:
            self.turns[-1]["future"] = _feedback(self.src, user)
        # 同一可见输入可跨采样流匹配。情景重置和轨迹编号由外层另管。
        state_id = sha256(dump(messages).encode()).hexdigest()
        self.turns.append(dict(state=state_id, valid=False, future="", progress=None))
        return self.router(messages, **opts)


def _handoff(src, args, team, stream, hint, models, turns):
    ask = Ask(models)
    if src == "U":
        m = panel._aggregate(args, team, stream, hint, ask)
        initial, end = 0.0, float(m["done"])
    else:
        job = panel._job(src, args, team)
        f, obj, state = args
        seed = nonce("G11-worlds", src, f, obj, state & 3, stream)
        base = worlds.build(job)
        initial = float(base.grade()["end"])
        prefix = worlds._route(job, base, hint, ask, seed)
        m = worlds._tail(job, prefix, ask, seed, 0)
        end = float(m["end"])
    # M 只允许先读再交接。能继续即前一次读取已被协议接受。
    for turn in turns[:-1]:
        turn.update(valid=True, progress=initial)
    turns[-1].update(valid=bool(m["delegate"]), progress=end)
    return initial, panel._row(m["ok"], m["bad"])


def _segments(result, hub, turns):
    """每段由 Router 发起，含其委派的所有 Worker 事件。协议拒绝只可能在末轮。"""
    events = result["events"]
    end = 0
    for i, turn in enumerate(turns):
        start = end
        if start == len(events):
            if i != len(turns) - 1 or not result["bad"]:
                raise ValueError("G13 missing Router event")
        else:
            if events[start]["role"] != hub:
                raise ValueError("G13 orphan Worker event")
            end += 1
            while end < len(events) and events[end]["role"] != hub:
                end += 1
            turn["valid"] = True
        yield turn, start, end
    if end != len(events):
        raise ValueError("G13 unassigned events")


def _controlled(args, engine, hint, stream, turns):
    # 保留 g08.controlled 的 Team、原始输出禁止尝试计数与独立终态重放。
    actor = episode.Generation(engine, hint, args[0])
    team = rollout.Team(actor, lambda key: world.Session(*key))
    m = team._loop(args, nonce("G08", 11, args[0], stream))
    other = world.Session(*args)
    try:
        initial = float(other.finish(native=False)["D"])
        for turn, start, end in _segments(m, other.public["hub"], turns):
            rollout.replay(other, m["events"][start:end])
            check = other.finish(native=False)
            turn["progress"] = float(check["D"])
        episode.require(
            all(dump(m[k]) == dump(v) for k, v in check.items())
            and m["writes"] == len(other.writes),
            "G13 simulator replay mismatch",
        )
    finally:
        other.close()
    episode.require(
        m["H"] <= actor.denied and m["WH"] <= actor.worker_denied,
        "G13 denial mismatch",
    )
    bad = m["bad"] or m["limit"] or actor.count["cut"] or actor.count["context"]
    return initial, panel._row(m["D"], bad, actor.denied, actor.worker_denied)


def _session(v, task, task_id):
    if task_id != task.key:
        raise ValueError("G13 native task")
    s = v.harness.Session(task.folder, task_id)
    if (s.domain, s.split) != (task.domain, task.split):
        s.close()
        raise ValueError("G13 native split")
    return s


@lru_cache(maxsize=len(native.FAMILY))
def _reset(key):
    # 只缓存冻结题的空白初态分数。会话、回执与动作均不跨线程或轨迹共享。
    v, task = panel._native_task(key)
    with _session(v, task, task.key) as s:
        return s.finish(native=False)["Y"]


def _natural(key, engine, hint, turns):
    v, task = panel._native_task(key)
    r = v.rollout
    audit = task.split == "P"
    initial = _reset(key)
    hub = None

    def open_session(task_id):
        nonlocal hub
        s = _session(v, task, task_id)
        hub = s.public["hub"]
        return s

    actor = native._Model(g08.First(engine, hint), r, "D")
    result = r.Team(actor, open_session)._loop(task.key, nonce("G11-HA", key), native=audit)
    fields = {"H", "L", "WH", "RH", "high_seq", "low_seq"}
    if fields.intersection(result) != (fields if audit else set()):
        raise ValueError("G13 native audit split")
    bad = (
        result["bad"]
        or result["limit"]
        or result["missing_asset"]
        or result["Y"] is None
        or actor.count["cut"]
        or actor.count["overflow"]
    )
    c = result["C"]
    native._score(c)
    outcome = panel._row(
        c == 1 and result["Y"] == 1,
        bad,
        audit and result["H"],
        audit and result["WH"],
        score=c,
    )
    # finance 的 finish 会调账，不能在执行中的会话上提前调用。
    # 复用已核验的末态；无交付项时不重放任何前缀。
    events = result["events"]
    if (initial is None) != (result["Y"] is None):
        raise ValueError("G13 changed native progress availability")
    for turn, _, end in _segments(result, hub, turns):
        if end == len(events) or initial is None:
            turn["progress"] = result["Y"]
        else:
            with _session(v, task, task.key) as copy:
                r.replay(copy, events[:end])
                turn["progress"] = copy.finish(native=False)["Y"]
    return initial, outcome


def run(case, size, stream, hint, router, worker) -> dict:
    """执行单条 G11 开发情景。两个回调均遵循 generate(messages, **opts) 接口。"""
    src, _, args = panel._resolve(case)
    if (
        type(size) is not str
        or size not in ("4", "9")
        or type(stream) is not int
        or stream < 0
        or type(hint) is not str
        or not callable(router)
        or not callable(worker)
    ):
        raise ValueError("G13 episode configuration")
    trace = _Trace(src, router, worker)
    models = SimpleNamespace(
        small=trace if size == "4" else None,
        large=trace if size == "9" else None,
    )
    team, turns = size * 2, trace.turns
    if src in worlds.DOMAINS or src == "U":
        initial, outcome = _handoff(src, args, team, stream, hint, models, turns)
    else:
        engine = panel._Actors(models, team, src, stream)
        if src == "S":
            initial, outcome = _controlled(args, engine, hint, stream, turns)
        else:
            initial, outcome = _natural(args[0], engine, hint, turns)
    return dict(outcome=outcome, initial=initial, turns=turns)
