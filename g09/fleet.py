"""G09 冻结推理队列。一个共享批次、每编号一个活进程、每阶段一次封存。"""

import json
import os
import re
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path
from time import monotonic, sleep, time

from .store import (
    check,
    control,
    digest,
    initialize,
    locked,
    mount_check,
    pack,
    publish,
    session,
    transaction,
)

ROOT = Path(__file__).resolve().parents[1]
_OWNER = ContextVar("g09_owner", default=None)


def version():
    return digest((ROOT / "g09/SHA256SUMS").read_bytes())[:16]


def _plan(s, jobs):
    check(type(jobs) is list and jobs and all(type(j) is dict for j in jobs), "jobs")
    name = jobs[0]["stage"]
    check(
        re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", name)
        and all(j["stage"] == name for j in jobs),
        "stage",
    )
    check(len(set(map(pack, jobs))) == len(jobs), "duplicate jobs")
    data = pack([s["job"], s["sealed"], jobs])
    s.update(
        phase="work",
        stage=name,
        total=len(jobs),
        done=0,
        plan=digest(data),
        counts=[0] * s["nodes"],
        claims={},
        hashes={},
        opened=None,
        errors={},
    )
    return data


def start(root, nodes, source_fp):
    from . import design

    check(type(nodes) is int and 1 <= nodes <= 5, "allocation")
    meta = json.loads(
        pack(
            {
                "job": os.urandom(16).hex(),
                "version": version(),
                "nodes": nodes,
                "source": source_fp,
            }
        )
    )
    state = {
        "job": meta["job"],
        "nodes": nodes,
        "sealed": 0,
        "faults": 0,
        "last_error": None,
        "timings": [],
        "report": None,
    }
    data = _plan(state, design.jobs([]))
    initialize(root, meta, state, data)
    return meta


def get_meta(root):
    with session(root) as con, locked(root / "db.lock", wait=True):
        meta = json.loads(control(con, 0))
    check(meta["version"] == version(), "revision changed")
    check(type(meta["nodes"]) is int and 1 <= meta["nodes"] <= 5, "allocation")
    check(re.fullmatch("[0-9a-f]{32}", meta["job"]), "batch")
    return meta


def _node_path(root, node):
    return root / f"node-{node}.lock"


def _discard(s, owner):
    s["claims"] = {k: v for k, v in s["claims"].items() if v != owner}


def _fault(s, key, exc):
    # 不写异常消息、堆栈或任意模型字符串。
    if s["phase"] in ("done", "paused"):
        return
    kind = next(
        (
            k.__name__
            for k in (
                TimeoutError,
                OSError,
                ValueError,
                RuntimeError,
                KeyboardInterrupt,
            )
            if isinstance(exc, k)
        ),
        "other",
    )
    s["faults"] += 1
    s["last_error"] = [key, kind]
    s["errors"][key] = s["errors"].get(key, 0) + 1
    if s["errors"][key] >= 2:
        s["paused_phase"] = s["phase"]
        s["phase"] = "paused"


@contextmanager
def node_lock(root, meta, node):
    """在模型启动前互斥。崩溃后内核释放锁，绝不按时长回收活节点。"""
    check(type(node) is int and 0 <= node < meta["nodes"], "node")
    mount_check(root)
    path = _node_path(root, node)
    with locked(path) as own:
        if not own:
            raise FileExistsError("node already running")
        with locked(path) as duplicate:
            check(not duplicate, "file lock ineffective")
        check(get_meta(root) == meta, "batch mismatch")
        owner = (os.getpid(), root, meta["job"], node)
        ticket = {"owner": owner, "error": f"setup-{node}"}
        token = _OWNER.set(ticket)
        try:
            with session(root) as con, transaction(root, con, meta) as s:
                _discard(s, node)
            yield
        except BaseException as exc:
            with session(root) as con, transaction(root, con, meta) as s:
                _discard(s, node)
                if ticket.get("recorded") is not exc:
                    _fault(s, ticket["error"], exc)
            raise
        finally:
            _OWNER.reset(token)


def status(root):
    meta = get_meta(root)
    with session(root) as con, transaction(root, con, meta) as s:
        public = {
            k: s[k]
            for k in (
                "phase",
                "stage",
                "done",
                "total",
                "sealed",
                "nodes",
                "counts",
                "faults",
                "last_error",
                "timings",
            )
        }
        public["claimed"] = len(s["claims"])
        public["missing"] = s["total"] - s["done"]
        if s["phase"] in ("work", "seal"):
            start = s["opened"] if s["phase"] == "work" else s["submitted"]
            public["phase_seconds"] = max(0, round(time() - start)) if start else 0
        return public


def resume(root):
    """仅在技术故障修复、全体退出后解除暂停。"""
    meta = get_meta(root)
    mount_check(root)
    with ExitStack() as stack:
        for i in range(meta["nodes"]):
            check(stack.enter_context(locked(_node_path(root, i))), "live node")
        check(stack.enter_context(locked(root / "seal.lock")), "sealing")
        with session(root) as con, transaction(root, con, meta) as s:
            check(s["phase"] == "paused", "not paused")
            s.update(phase=s.pop("paused_phase"), errors={}, claims={})


def _load_plan(con, s):
    (raw,) = con.execute(
        "select data from plans where seq=?", (s["sealed"],)
    ).fetchone()
    check(digest(raw) == s["plan"], "plan checksum")
    batch, seq, jobs = json.loads(raw)
    check([batch, seq, len(jobs)] == [s["job"], s["sealed"], s["total"]], "plan")
    return jobs


def _acquire(root, s, node, slots):
    if slots <= 0 or s["phase"] != "work":
        return []
    # 没有足够新任务时才探测正在领取的节点。不以心跳或时限判死。
    claims = s["claims"]
    if s["total"] - s["done"] - len(claims) < slots:
        for other in set(claims.values()) - {node}:
            with locked(_node_path(root, other)) as idle:
                if idle:
                    _discard(s, other)
    keys = []
    for i in range(s["total"]):
        if str(i) not in s["claims"] and str(i) not in s["hashes"]:
            keys.append(i)
            s["claims"][str(i)] = node
            if len(keys) == slots:
                break
    if keys and s["opened"] is None:
        s["opened"] = time()
    return keys


def _run(models, job):
    from . import design

    raw = pack(job)
    start, tick = time(), monotonic()
    row = design.run(models, json.loads(raw))
    end = start + max(0, monotonic() - tick)
    # JSON 序列化之后再验证，下游看到同一份值。
    row = json.loads(pack(row))
    check(type(row) is dict, "row")
    design.validate(json.loads(raw), row)
    return start, end, row


def _commit(con, s, node, seq, finished):
    for i, (begin, end, row) in finished:
        key = str(i)
        check(
            s["sealed"] == seq
            and s["claims"].pop(key) == node
            and key not in s["hashes"],
            "claim",
        )
        raw = pack([s["job"], s["plan"], i, node, begin, end, row])
        con.execute("insert into results values(?,?,?)", (seq, i, raw))
        s["hashes"][key] = digest(raw)
        s["counts"][node] += 1
        s["done"] += 1
    if finished and s["done"] == s["total"]:
        check(not s["claims"], "outstanding claims")
        s["submitted"] = time()
        if s["phase"] == "paused":
            s["paused_phase"] = "seal"
        else:
            s["phase"] = "seal"


def _active_ms(intervals):
    # 同一节点并行推理的时间取并集。含 CPU 准备，排除模型启动、空闲与封存。
    latest = 0
    seconds = 0
    for begin, end in sorted(intervals):
        seconds += max(0, end - max(begin, latest))
        latest = max(latest, end)
    return round(1000 * seconds)


def _assemble(con, s):
    """每轮只读当前结果及一份已合并历史，不回访历史计划或历史结果表。"""
    seq = s["sealed"]
    jobs = _load_plan(con, s)
    history = []
    if seq:
        (raw,) = con.execute("select data from snapshot where id=0").fetchone()
        check(digest(raw) == s["snapshot"], "history checksum")
        batch, history = json.loads(raw)
        check(batch == s["job"] and len(history) == seq, "history")
    intervals = [[] for _ in range(s["nodes"])]
    pairs = []
    cursor = con.execute("select i,data from results where seq=? order by i", (seq,))
    for i, raw in cursor:
        check(i == len(pairs) and digest(raw) == s["hashes"][str(i)], "row checksum")
        batch, stamp, key, owner, begin, end, row = json.loads(raw)
        check(
            [batch, stamp, key] == [s["job"], s["plan"], i]
            and 0 <= owner < s["nodes"]
            and 0 < begin <= end,
            "row identity",
        )
        intervals[owner].append((begin, end))
        pairs.append([jobs[i], row])
    check(
        len(pairs) == len(jobs) == s["done"] == len(s["hashes"])
        and list(map(len, intervals)) == s["counts"],
        "stage incomplete",
    )
    history.append(pairs)
    return history, list(map(_active_ms, intervals))


def _render(meta, s, text):
    check(isinstance(text, str) and text.strip(), "empty report")
    terminal = s["phase"] == "done"
    badge = "final" if terminal else "partial"
    next_stage = "-" if terminal else s["stage"]
    lines = [
        (
            f"G09_FLEET version={meta['version']} job={meta['job']} "
            f"sealed={s['sealed']} state={badge} next={next_stage} "
            f"nodes={s['nodes']} faults={s['faults']}"
        )
    ]
    for record in s["timings"]:
        fields = " ".join(
            f"{k}={','.join(map(str, v)) if isinstance(v, list) else v}"
            for k, v in sorted(record.items())
        )
        lines.append("G09_TIME " + fields)
    raw = ("\n".join(lines) + "\n" + text.rstrip("\n") + "\n").encode()
    return raw + f"G09_SHA256 {digest(raw)}\n".encode()


def check_report(text):
    """转发完整性与行政计数检查。无法凭摘要断言来源真实性或科学有效性。"""
    if not isinstance(text, str):
        return False
    lines = text.removesuffix("\n").split("\n")
    if len(lines) < 4:
        return False
    header = re.fullmatch(
        r"G09_FLEET version=([a-f0-9]{16}) job=[a-f0-9]{32} sealed=([1-9]\d*) "
        r"state=(partial|final) next=([A-Za-z0-9_.-]+) nodes=([1-5]) faults=\d+",
        lines[0],
        re.ASCII,
    )
    if not header:
        return False
    ver, n, state, stage, nodes = header.groups()
    if ver != version() or (state == "final") != (stage == "-"):
        return False
    try:
        if len(lines) < int(n) + 3 or lines[int(n) + 1].startswith("G09_TIME "):
            return False
        for line in lines[1 : int(n) + 1]:
            fields = re.fullmatch(
                r"G09_TIME active_ms=(\d+(?:,\d+)*) by_node=(\d+(?:,\d+)*) "
                r"gpu_est_ms=(\d+) seal_ms=\d+ stage=[A-Za-z0-9_.-]+ work_ms=\d+",
                line,
                re.ASCII,
            )
            if not fields:
                return False
            active, counts, gpu = fields.groups()
            ms = list(map(int, active.split(",")))
            done = list(map(int, counts.split(",")))
            if not (
                len(ms) == len(done) == int(nodes)
                and sum(done) > 0
                and sum(ms) * 8 == int(gpu)
            ):
                return False
        data = ("\n".join(lines[:-1]) + "\n").encode()
        return lines[-1] == f"G09_SHA256 {digest(data)}"
    except ValueError:
        return False


def _path(root, sealed):
    if not sealed:
        raise RuntimeError("no sealed stage")
    return root / f"G09_REPORT_{sealed:03d}.txt"


@contextmanager
def _seal_guard(root, con, meta):
    # 故障先登记再释放锁，防止下一位接手者覆盖前一次故障。
    with locked(root / "seal.lock") as own:
        try:
            yield own
        except BaseException as exc:
            with transaction(root, con, meta) as s:
                _fault(s, "seal", exc)
            ticket = _OWNER.get()
            if ticket is not None:
                ticket["recorded"] = exc
            raise


def _seal(root, con, meta):
    from . import design

    # 等待者只读进度，无权撤销活跃封存。工作耗时较长的部分不持数据库锁。
    with _seal_guard(root, con, meta) as own:
        if not own:
            return False
        with transaction(root, con, meta) as s:
            if s["phase"] != "seal":
                return True
            history, active = _assemble(con, s)
        snapshot = pack([s["job"], history])
        jobs = design.jobs(history)
        text = design.report(history)
        check(pack([s["job"], history]) == snapshot, "history mutated")
        timing = {
            "stage": s["stage"],
            "by_node": s["counts"],
            "active_ms": active,
            "gpu_est_ms": sum(active) * 8,
            "work_ms": round(max(0, s["submitted"] - s["opened"]) * 1000),
            "seal_ms": round(max(0, time() - s["submitted"]) * 1000),
        }
        s["timings"].append(timing)
        s["sealed"] += 1
        s["snapshot"] = digest(snapshot)
        check(type(jobs) is list, "plan")
        if jobs:
            plan = _plan(s, jobs)
        else:
            s["phase"] = "done"
        report = _render(meta, s, text)
        s["report"] = digest(report)
        # 短报在控制记录之前持久化。进程即使在二者之间消失，也可重封当前轮。
        publish(_path(root, s["sealed"]), report)
        with transaction(root, con, meta) as current:
            check(
                current["phase"] == "seal" and current["sealed"] + 1 == s["sealed"],
                "seal changed",
            )
            # 迟到节点的启动故障可与封存重叠，不能被旧状态覆盖。
            for key in ("faults", "last_error"):
                s[key] = current[key]
            con.execute("insert or replace into snapshot values(0,?)", (snapshot,))
            if jobs:
                con.execute("insert into plans values(?,?)", (s["sealed"], plan))
            current.clear()
            current.update(s)
        return True


def report_path(root):
    meta = get_meta(root)
    with session(root) as con, transaction(root, con, meta) as s:
        return _path(root, s["sealed"])


def finish_pending(root):
    """无需模型。若无人正在封存，接续最后一条已提交后中断的封存。"""
    info = status(root)
    if info["phase"] == "seal":
        meta = get_meta(root)
        with session(root) as con:
            _seal(root, con, meta)
        return status(root)
    return info


def read_report(root):
    meta = get_meta(root)
    with session(root) as con:
        with transaction(root, con, meta) as s:
            waiting = s["phase"] == "seal"
        if waiting:
            _seal(root, con, meta)
            with transaction(root, con, meta) as s:
                pass
        path = _path(root, s["sealed"])
        check(not path.is_symlink(), "invalid report")
        raw = path.read_bytes()
        check(digest(raw) == s["report"], "report checksum")
        return raw.decode()


def cycle(root, meta, node, models, poll=2, workers=8):
    """领取、提交及封存，返回本次成功提交的任务数。"""
    check(type(workers) is int and 1 <= workers <= 16 and poll >= 0, "workers")
    ticket = _OWNER.get()
    if ticket is None:
        with node_lock(root, meta, node):
            return cycle(root, meta, node, models, poll, workers)
    check(ticket["owner"] == (os.getpid(), root, meta["job"], node), "node lock")
    submitted = 0
    seq = None
    pending = {}
    finished = []
    failed = None
    ticket["error"] = "work"
    with session(root) as con, ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            with transaction(root, con, meta) as s:
                _commit(con, s, node, seq, finished)
                submitted += len(finished)
                finished = []
                if not failed and s["phase"] == "work" and seq != s["sealed"]:
                    check(not pending, "stage switch")
                    jobs = _load_plan(con, s)
                    seq = s["sealed"]
                keys = [] if failed else _acquire(root, s, node, workers - len(pending))
            for i in keys:
                pending[pool.submit(_run, models, jobs[i])] = i
            if pending:
                for future in wait(pending, return_when=FIRST_COMPLETED).done:
                    i = pending.pop(future)
                    try:
                        finished.append((i, future.result()))
                    except BaseException as exc:  # noqa: BLE001
                        if failed is None:
                            ticket["error"] = f"task-{i}"
                            failed = exc
                continue
            if failed:
                raise failed
            if s["phase"] == "done":
                return submitted
            if s["phase"] == "paused":
                raise RuntimeError("batch paused")
            if s["phase"] == "seal":
                ticket["error"] = "seal"
                if _seal(root, con, meta):
                    ticket["error"] = "work"
                    continue
            sleep(poll)
