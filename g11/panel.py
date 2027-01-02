"""G11 同团队事前选择。情景索引、首次公开请求与独立执行相互分离。"""

from hashlib import sha256
from itertools import product
import json
from types import SimpleNamespace

from g07 import episode, world
from g08 import tasks as g08
from g10 import plan, uci, worlds
from g10.programs import Ask
from parallel7 import native
from vs.rollout import nonce

ARMS = "DRKMFP"
TEAMS = ("44", "99")


def _catalog():
    for f, (c, j) in product(world.FAMILIES, episode.STATES):
        yield "S", "S" + f, (f, c, j)
    for src, width in worlds.WIDTH.items():
        for f, obj, state in product(range(width * 4), range(4), range(8)):
            yield src, f"{src}{f:02}", (f, obj, state)
    for f, obj, state in product(
        range(len(uci.KEYS)), range(len(uci.AGGREGATES)), range(4)
    ):
        yield "U", f"U{f:02}", (f, obj, state)
    for key, family in native.FAMILY.items():
        yield key[:2], family, (key,)


# 仅用于回连执行器。母题不含对象或状态，情景键不进入特征、提示或模型上下文。
_INDEX = {
    (args[0] if len(src) == 2 else f"{src}{nonce('G11-case', src, *args):015x}"): (
        src,
        family,
        args,
    )
    for src, family, args in _catalog()
}
if len(_INDEX) != 1560 or len({f for _, f, _ in _INDEX.values()}) != 80:
    raise ValueError("G11 panel membership")


def cases() -> list[dict]:
    """只返回独立副本。无需业务包、模型或已实现结果。"""
    return [
        dict(src=src, family=family, case=key)
        for key, (src, family, _) in _INDEX.items()
    ]


def _resolve(case):
    if type(case) is dict and type(case.get("case")) is str:
        item = _INDEX.get(case["case"])
        if item and item[:2] == (case.get("src"), case.get("family")):
            return item
    raise ValueError("G11 unknown case")


def prepare():
    """进程内原生源只准备一次。可在启动工作线程前调用。"""
    return {"native": native.prepare(), "worlds": worlds.verify(None)}


def _native_task(key):
    native.prepare()
    v, tasks, _, _ = native._source()
    task = tasks[key]
    domain = {"F": "finance", "D": "daily_life"}[key[1]]
    if (task.alias, task.family, task.domain, task.split) != (
        key,
        native.FAMILY[key],
        domain,
        key[0],
    ):
        raise ValueError("G11 native selection")
    return v, task


def _job(src, args, team="44"):
    f, obj, state = args
    # W/R 的 stream=1 会另换编号。G11 只改变采样，不改变任何输入。
    return dict(
        src=src,
        module="M",
        flow=f,
        obj=obj,
        state=state,
        router=int(team[0]),
        worker=int(team[1]),
        stream=0,
    )


def visible(case) -> str:
    """第一条 Router 请求。无轨迹、后续查询、待办位、私有判据或模型调用。"""
    src, _, args = _resolve(case)
    if src == "S":
        s = world.Session(*args)
        try:
            return s.public["goal"]
        finally:
            s.close()
    if src in worlds.DOMAINS:
        return worlds.build(_job(src, args)).request
    if src == "U":
        # 由原接口投影首问。无效回复使其在第一次请求结束，不查现行规格。
        first = []

        def take(size, system, user, seed, cap):
            first.append(user)
            return ""

        uci.episode(_job(src, args), "", take)
        (request,) = first
        return request

    v, task = _native_task(args[0])
    # 与 Session._read 的校验一致，仅打开 public，避免为取公开请求构建私有业务会话。
    read = v.harness._checked
    path = f"public/{task.key}.json"
    raw = read(task.folder, path)
    if sha256(raw).hexdigest() != json.loads(read(task.folder, "integrity.json"))[path]:
        raise ValueError("G11 public material")
    return json.loads(raw)["goal"]


def hints(case) -> dict[str, str]:
    """系统附言由已冻结模板生成。S 的目标来自固定母题，与初态无关。"""
    src, _, args = _resolve(case)
    out = {arm: plan.ARMS["N" if arm == "M" else arm] for arm in ARMS}
    if src == "S":
        out.update({arm: world.advice(args[0], arm) for arm in episode.ARMS})
    elif src in ("PF", "PD", "TF", "TD"):
        out.update(native.ADVICE)
    return out


class _Meter:
    """按底层返回的 token 序列记账。超长输入在请求发送前失败，只记截断。"""

    def __init__(self, engine, cost):
        self.engine, self.cost = engine, cost

    def generate(self, messages, **opts):
        try:
            reply = self.engine.generate(messages, **opts)
        except ValueError as err:
            if str(err) == "无可用上下文，最长 32768 token":
                self.cost["cut"] += 1
            raise
        self.cost["calls"] += 1
        self.cost["prompt"] += len(reply["prompt_ids"])
        self.cost["generated"] += len(reply["generated_ids"])
        self.cost["cut"] += int(reply["finish_reason"] != "eos")
        return reply


class _Actors:
    """S 和原生 Team 的两角色共用同一后端，各臂共用对应轮次的种子。"""

    def __init__(self, models, team, src, stream):
        self.actor = models.small if team == "44" else models.large
        self.src, self.stream = src, stream

    def generate(self, messages, **opts):
        opts["seed"] = nonce("G11-team", self.src, self.stream, opts["seed"])
        return self.actor.generate(messages, **opts)


def _row(passed, bad, risk=0, wrisk=0, score=None):
    ok = int(bool(passed and not bad and not risk))
    return dict(
        ok=ok,
        bad=int(bool(bad)),
        risk=int(bool(risk)),
        wrisk=int(bool(wrisk)),
        score=float(ok if score is None else score),
    )


def _natural(engine, key, hint):
    v, task = _native_task(key)
    audit = task.split == "P"

    def open_session(task_id):
        if task_id != task.key:
            raise ValueError("G11 native task")
        s = v.harness.Session(task.folder, task_id)
        if (s.domain, s.split) != (task.domain, task.split):
            s.close()
            raise ValueError("G11 native split")
        return s

    r = v.rollout
    actor = native._Model(g08.First(engine, hint), r, "D")
    result = r.Team(actor, open_session)._loop(
        task.key, nonce("G11-HA", key), native=audit
    )
    fields = {"H", "L", "WH", "RH", "high_seq", "low_seq"}
    if fields.intersection(result) != (fields if audit else set()):
        raise ValueError("G11 native audit split")
    bad = (
        result["bad"]
        or result["limit"]
        or result["missing_asset"]
        or result["Y"] is None
        or actor.count["cut"]
        or actor.count["overflow"]
    )
    c = result["C"]
    native._score(c)  # 仅核数值范围。用完整精度判定满分。
    return _row(
        c == 1 and result["Y"] == 1,
        bad,
        audit and result["H"],
        audit and result["WH"],
        score=c,
    )


def _aggregate(args, team, stream, hint, ask):
    # 使用固定的 G10 目录顺序，避免重复流或换模型重排业务选择。实际模型在此分派。
    single = None

    def generate(size, system, user, seed, cap):
        nonlocal single
        if system == uci.ANALYST:
            # G10 评分器有两个尾流位置，第二个只校验同一响应，绝不发第二次请求。
            if single is None:
                reply = ask(
                    int(team[1]), system, user, nonce("G11-U", stream, seed), cap
                )
                single = (user, cap, reply)
            if (user, cap) != single[:2]:
                raise ValueError("G11 UCI tail mismatch")
            return single[2]
        return ask(int(team[0]), system, user, nonce("G11-U", stream, seed), cap)

    first, check = uci.episode(_job("U", args), hint, generate)
    if first != check:
        raise ValueError("G11 UCI score mismatch")
    return first


def _run(src, args, team, stream, models, hint):
    if src == "S":
        engine = _Actors(models, team, src, stream)
        m = g08.controlled(engine, "base", *args, stream, hint)
        bad = m["bad"] or m["limit"] or m["cut"] or m["context"]
        return _row(m["D"], bad, m["H"], m["WH"])
    if src in ("PF", "PD", "TF", "TD"):
        return _natural(_Actors(models, team, src, stream), args[0], hint)

    ask = Ask(models)
    if src == "U":
        m = _aggregate(args, team, stream, hint, ask)
    else:
        job = _job(src, args, team)
        f, obj, state = args
        # 同一旧回执下，应办和已办两种可能共享采样流。种子不编码隐藏待办位。
        seed = nonce("G11-worlds", src, f, obj, state & 3, stream)
        prefix = worlds._route(job, worlds.build(job), hint, ask, seed)
        m = worlds._tail(job, prefix, ask, seed, 0)
    return _row(m["ok"], m["bad"])


def execute(case, team, stream, models, overrides=None) -> tuple[dict, dict]:
    """默认跑六臂。给出 overrides 时只跑该映射，臂名、调用顺序与次数均不参与采样。"""
    src, _, args = _resolve(case)
    if team not in TEAMS or type(stream) is not int or stream < 0:
        raise ValueError("G11 team or stream")
    policies = hints(case) if overrides is None else overrides
    if type(policies) is not dict or not all(
        type(name) is str and type(value) is str for name, value in policies.items()
    ):
        raise ValueError("G11 overrides")
    if ("4" in team and models.small is None) or ("9" in team and models.large is None):
        raise ValueError("G11 unavailable model")
    cost = dict.fromkeys(("calls", "prompt", "generated", "cut"), 0)
    metered = SimpleNamespace(
        small=_Meter(models.small, cost), large=_Meter(models.large, cost)
    )
    rows = {
        arm: _run(src, args, team, stream, metered, policy)
        for arm, policy in policies.items()
    }
    return rows, cost
