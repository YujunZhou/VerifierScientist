"""G13 整节点队列。锁与事务使用 G09 的共享盘实现。"""

from contextlib import ExitStack
from copy import deepcopy
from graphlib import TopologicalSorter
import json
import math
from pathlib import Path
import re
import secrets
from time import monotonic, sleep, time
import zlib

from g09 import store
from g09.store import check, digest, locked, pack, publish, session, transaction


# 同一可执行快照。上层另校验 meta.version 对应的模型、协议和执行代码。
_ENGINE = digest(Path(__file__).read_bytes() + Path(store.__file__).read_bytes())
_IDLE_LIMIT = 1800  # 单次连续无任务的等待。执行中的任务没有时间上限。


def _validate(meta, jobs):
    check(
        isinstance(meta, dict) and type(meta.get("n")) is int and 1 <= meta["n"] <= 25,
        "1..25 nodes",
    )
    check(type(meta.get("version")) is str and meta["version"].strip(), "version")
    check(type(jobs) is list and jobs, "empty batch")
    graph = {}
    for j in jobs:
        check(type(j) is dict, "job")
        key, deps = j.get("id"), j.get("needs")
        check(
            type(key) is str
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", key)
            and key not in graph,
            "unsafe or duplicate id",
        )
        check(
            type(deps) is list
            and all(type(p) is str for p in deps)
            and len(set(deps)) == len(deps),
            "needs",
        )
        check(
            j.get("size") in ("4", "9")
            and type(j.get("fold")) is int
            and type(j.get("method")) is str
            and j["method"],
            "job fields",
        )
        graph[key] = deps
    check(all(p in graph for deps in graph.values() for p in deps), "unknown dependency")
    return tuple(TopologicalSorter(graph).static_order())


def prepare(root, meta, jobs):
    """仅建新批次。READY 的原子发布标志建批已完成。"""
    _validate(meta, jobs)
    root = Path(root)
    marker = pack(dict(meta=meta, jobs=jobs, engine=_ENGINE, nonce=secrets.token_hex(16)))
    identity = dict(job=digest(marker))
    state = dict(
        **identity,
        active={},
        waiting=[],
        done=[],
        failed={},
        faults=[],
        revision=0,
        published=-1,
        probe=0,
    )
    store.initialize(root, identity, state, b"")
    publish(root / "READY", marker)


def _load(root):
    store.mount_check(root)
    raw = (root / "READY").read_bytes()
    plan = json.loads(raw)
    check(plan["engine"] == _ENGINE, "different fleet implementation")
    return dict(job=digest(raw)), plan["meta"], plan["jobs"]


def metadata(root):
    root = Path(root)
    identity, meta, _ = _load(root)
    with session(root) as c, transaction(root, c, identity):
        return meta


def _encode(identity, key, value):
    check(type(value) is dict, "execute must return a dict")
    data = zlib.compress(pack(value), 1)
    return digest(pack([identity, key]) + data).encode() + data


def _decode(identity, key, raw):
    check(
        digest(pack([identity, key]) + raw[64:]).encode() == raw[:64],
        "damaged result or different batch",
    )
    return json.loads(zlib.decompress(raw[64:]))


def result(root, id):
    """直接读取单条已提交结果。未完成或不存在的 id 抛出 KeyError。"""
    root = Path(root)
    identity, _, _ = _load(root)
    with session(root) as c, transaction(root, c, identity) as s:
        if id not in s["done"]:
            raise KeyError(id)
        row = c.execute(
            "select data from results where seq=0 and i=?", (s["done"].index(id),)
        ).fetchone()
        check(row is not None, "missing result")
    return _decode(identity, id, row[0])


def _pending(s, jobs, order):
    excluded = set(s["failed"])
    for k in order:
        if not excluded.isdisjoint(jobs[k]["needs"]):
            excluded.add(k)
    pending = jobs.keys() - excluded - s["active"].keys() - set(s["done"])
    return pending, excluded - s["failed"].keys()


def _status(s, jobs, order):
    pending, blocked = _pending(s, jobs, order)
    state = "running"
    if not pending and not s["active"]:
        state = "paused" if s["failed"] else "final"
    return dict(
        state=state,
        done=len(s["done"]),
        n_jobs=len(jobs),
        active=s["active"],
        waiting=s["waiting"],
        failed=s["failed"],
        blocked=[k for k in jobs if k in blocked],
        errors=len(s["faults"]),
        report_pending=s["revision"] != s["published"],
    )


def status(root):
    root = Path(root)
    identity, meta, jobs = _load(root)
    order = _validate(meta, jobs)
    with session(root) as c, transaction(root, c, identity) as s:
        return _status(s, {j["id"]: j for j in jobs}, order)


def _release(s, node):
    if node in s["waiting"]:
        s["waiting"].remove(node)
    for k, owner in list(s["active"].items()):
        if owner == node:
            del s["active"][k]


def _claim(root, s, node, jobs, order, first, idle):
    # 首次接管同编号的遗留领取。全队共用低频探测，时间不参与所有权判断。
    if first:
        _release(s, node)
    now = time()
    if first or abs(now - s["probe"]) >= 15:
        s["probe"] = now
        for other in set(s["active"].values()).union(s["waiting"]) - {node}:
            with locked(root / f"node-{other}.lock") as free:
                if free:
                    _release(s, other)

    pending, _ = _pending(s, jobs, order)
    done = set(s["done"])
    for key, j in jobs.items():
        if key in pending and done.issuperset(j["needs"]):
            _release(s, node)
            s["active"][key] = node
            return key, False

    # 每个在执行或待执行的前置最多接手一个后继。只有并行分叉需要多留节点。
    available = pending.union(s["active"])
    slots = 0
    for key in order:
        if key in pending:
            for parent in jobs[key]["needs"]:
                if parent in available:
                    available.remove(parent)
                    break
            else:
                slots += 1
    waiting = s["waiting"]
    rank = waiting.index(node) if node in waiting else len(waiting)
    if rank < slots and idle < _IDLE_LIMIT:
        if node not in waiting:
            waiting.append(node)
        return None, True
    _release(s, node)
    return None, False


def _finish(root, c, identity, node, key, job, execute):
    try:
        raw = _encode(identity, key, execute(deepcopy(job)))
    except Exception as exc:
        fault = type(exc).__name__
    else:
        fault = None
    with transaction(root, c, identity) as s:
        check(s["active"].pop(key) == node, "lost claim")
        if fault:
            s["failed"][key] = fault
            s["faults"].append([key, node, fault])
        else:
            c.execute("insert into results values(0,?,?)", (len(s["done"]), raw))
            s["done"].append(key)
        s["revision"] += 1


def _report(root, c, identity, meta, jobs, order, cache, render):
    # 独占发布，允许计算和提交同时继续。按完成序号增读，避免每轮全盘扫描。
    with locked(root / "report.lock", wait=True):
        with transaction(root, c, identity) as s:
            revision = s["revision"]
            if s["published"] == revision and (root / "LATEST.txt").is_file():
                return
            state = _status(s, jobs, order)["state"]
            rows = c.execute(
                "select i,data from results where seq=0 and i>=? order by i", (len(cache),)
            ).fetchall()
        for i, raw in rows:
            check(i == len(cache) and i < len(s["done"]), "damaged result index")
            key = s["done"][i]
            cache[key] = _decode(identity, key, raw)
        check(len(cache) == len(s["done"]), "incomplete result set")
        text = render(meta, list(jobs.values()), dict(cache), state)
        check(isinstance(text, str) and text.strip(), "empty report")
        publish(root / "LATEST.txt", text.encode("utf-8"))
        with transaction(root, c, identity) as current:
            current["published"] = revision


def run(root, node, execute, render, *, version=None, poll=3):
    """独占节点号直至退出。回调 render 必须只读并只输出匿名文字。"""
    root = Path(root)
    identity, meta, plan = _load(root)
    order = _validate(meta, plan)
    jobs = {j["id"]: j for j in plan}
    check(version is None or version == meta["version"], "different version")
    check(type(node) is int and 0 <= node < meta["n"], "node")
    check(math.isfinite(poll) and 0 < poll <= 60, "poll interval")
    lock = root / f"node-{node}.lock"
    with locked(lock) as own, session(root) as c:
        if not own:
            raise FileExistsError("node busy")
        with locked(lock) as duplicate:
            check(not duplicate, "ineffective node lock")
        first, cache = True, {}
        _report(root, c, identity, meta, jobs, order, cache, render)
        idle_start = monotonic()
        while True:
            with transaction(root, c, identity) as s:
                key, wait = _claim(root, s, node, jobs, order, first, monotonic() - idle_start)
                first = False
            if key is not None:
                _finish(root, c, identity, node, key, jobs[key], execute)
                _report(root, c, identity, meta, jobs, order, cache, render)
                idle_start = monotonic()
            else:
                if s["revision"] != s["published"]:
                    _report(root, c, identity, meta, jobs, order, cache, render)
                if not wait:
                    return _status(s, jobs, order)["state"]
                sleep(poll)


def resume(root):
    """全部节点已退出且人工处理故障后，重新开放失败项，保留完成项及故障历史。"""
    root = Path(root)
    identity, meta, jobs = _load(root)
    order = _validate(meta, jobs)
    with ExitStack() as locks:
        for node in range(meta["n"]):
            check(locks.enter_context(locked(root / f"node-{node}.lock")), "live node")
        with session(root) as c, transaction(root, c, identity) as s:
            check(len(s["done"]) < len(jobs), "already final")
            s["failed"].clear()
            s["active"].clear()
            s["waiting"].clear()
            s["revision"] += 1
            return _status(s, {j["id"]: j for j in jobs}, order)
