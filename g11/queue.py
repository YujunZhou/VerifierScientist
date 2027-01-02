"""Single-model, stage-synchronous queue. Each node owns its slot until exit."""

import json
import math
import zlib
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import monotonic, sleep, time

from g09.store import (
    check,
    connect,
    digest,
    locked,
    mount_check,
    pack,
    publish,
    session,
)

_FIELDS = ("calls", "prompt", "generated", "cut")


def _freeze(value):
    raw = zlib.compress(pack(value), 1)
    return digest(raw).encode() + raw


def _thaw(blob):
    check(digest(blob[64:]).encode() == blob[:64], "damaged queue record")
    return json.loads(zlib.decompress(blob[64:]))


def _validate(m):
    check(
        type(m) is dict and type(m.get("n")) is int and 1 <= m["n"] <= 25, "1..25 nodes"
    )
    check(
        "source" in m
        and all(type(m.get(k)) is str and m[k] for k in ("size", "batch", "ver")),
        "metadata",
    )


def _plan(ctx, jobs, m):
    check(
        type(ctx) is dict
        and type(ctx.get("stage")) is str
        and ctx["stage"]
        and ctx.get("size", m["size"]) == m["size"],
        "stage or model",
    )
    check(type(jobs) is list, "jobs")
    return ctx["stage"], _freeze(ctx), [_freeze(j) for j in jobs]


def _schedule(c, name, raw, jobs):
    now = time()
    c.execute(
        "insert into stages(stage,n,started,ready) values(?,?,?,?)",
        (name, len(jobs), now, None if jobs else now),
    )
    c.execute("insert into contexts values(?,?)", (name, raw))
    c.executemany(
        "insert into work(stage,i,spec) values(?,?,?)",
        ((name, i, item) for i, item in enumerate(jobs)),
    )


def start(root, meta, ctx, jobs):
    root = Path(root)
    _validate(meta)
    check(not root.exists(), "fresh directory required")
    mount_check(root.parent)
    first = _plan(ctx, jobs, meta)
    marker = _freeze(meta)
    root.mkdir(mode=0o700)
    with locked(root / "db.lock", wait=True):
        c = connect(root, create=True)
        try:
            with c:
                c.execute("begin immediate")
                c.execute("create table identity(hash text primary key)")
                c.execute("insert into identity values(?)", (digest(pack(meta)),))
                c.execute("""create table stages(
                    stage text primary key, n integer, started real, ready real, sealed real,
                    done integer default 0, paused integer default 0, errors integer default 0,
                    fault text default '', probe real default 0, participants integer default 0,
                    calls integer default 0, prompt integer default 0, generated integer default 0,
                    cut integer default 0, ms integer default 0)""")
                c.execute(
                    "create table contexts(stage text primary key, data blob not null)"
                )
                c.execute("""create table work(
                    stage text, i integer, spec blob not null, owner integer, result blob,
                    primary key(stage,i)) without rowid""")
                c.execute(
                    "create index pending on work(stage,owner,i) where result is null"
                )
                _schedule(c, *first)
        finally:
            c.close()
    publish(root / "READY", marker)
    return meta


def meta(root):
    root = Path(root)
    mount_check(root)
    m = _thaw((root / "READY").read_bytes())
    _validate(m)
    return m


@contextmanager
def _txn(root, c, m):
    with locked(root / "db.lock", wait=True), c:
        check(
            c.execute("select hash from identity").fetchone() == (digest(pack(m)),),
            "different batch",
        )
        yield


def _info(row):
    name, n, start, ready, sealed, done, paused, errors, fault, _, mask, *counts = row
    cost = dict(zip((*_FIELDS, "ms"), counts, strict=True))
    cost.update(
        nodes=mask.bit_count(),
        wall_ms=max(0, round(1000 * ((ready or time()) - start))),
    )
    return dict(
        stage=name,
        n=n,
        done=done,
        sealed=sealed is not None,
        errors=errors,
        fault=fault,
        cost=cost,
        state="final" if sealed is not None else "paused" if paused else "running",
    )


def _current(c):
    return _info(
        c.execute("select * from stages order by rowid desc limit 1").fetchone()
    )


def status(root):
    root = Path(root)
    m = meta(root)
    with session(root) as c, _txn(root, c, m):
        rows = [_info(row) for row in c.execute("select * from stages order by rowid")]
    return dict(
        rows[-1],
        sealed=sum(s["sealed"] for s in rows),
        stages={s["stage"]: s for s in rows},
    )


def _release(c, node):
    c.execute("update work set owner=null where owner=? and result is null", (node,))


def _adopt(root, c, name, node, poll):
    # 时间仅限制探测频率。必须取得对方的进程锁才可回领。
    now = time()
    if not c.execute(
        "update stages set probe=? where stage=? and abs(probe-?)>=?",
        (now, name, now, max(0.05, poll)),
    ).rowcount:
        return
    owners = c.execute(
        """select distinct owner from work where stage=?
        and result is null and owner is not null and owner!=?""",
        (name, node),
    ).fetchall()
    for (other,) in owners:
        with locked(root / f"node-{other}.lock") as free:
            if free:
                _release(c, other)


def _claim(c, name, node, capacity):
    items = c.execute(
        """select i,spec from work where stage=? and owner is null
        and result is null order by i limit ?""",
        (name, capacity),
    ).fetchall()
    if items:
        c.executemany(
            "update work set owner=? where stage=? and i=?",
            ((node, name, i) for i, _ in items),
        )
    return items


def _pause(c, name, fault):
    check(
        c.execute(
            """update stages set paused=1,errors=errors+1,fault=?
        where stage=? and sealed is null""",
            (fault, name),
        ).rowcount
        == 1,
        "sealed stage",
    )
    print("G11_FAULT", name, fault, flush=True)


def _execute(execute, ctx, item, models):
    i, raw = item
    start = monotonic()
    try:
        value, cost = execute(ctx, _thaw(raw), models)
        check(
            type(cost) is dict
            and all(type(cost.get(k)) is int and 0 <= cost[k] < 2**63 for k in _FIELDS),
            "cost receipt",
        )
        result = _freeze(value)
        ms = round(1000 * (monotonic() - start))
        return i, result, tuple(cost[k] for k in _FIELDS) + (ms,), None
    except Exception as exc:
        return i, None, None, f"execute/{i}/{type(exc).__name__}"


def _commit(c, name, node, finished):
    for i, raw, counts, fault in finished:
        check(
            c.execute(
                """update work set result=?,owner=? where stage=?
            and i=? and owner=? and result is null""",
                (raw, None if fault else node, name, i, node),
            ).rowcount
            == 1,
            "lost claim",
        )
        if fault:
            _pause(c, name, fault)
            continue
        check(
            c.execute(
                """update stages set done=done+1,participants=participants|?,
            calls=calls+?,prompt=prompt+?,generated=generated+?,cut=cut+?,ms=ms+?,
            ready=case when done+1=n then ? else null end
            where stage=? and sealed is null and done<n""",
                (1 << node, *counts, time(), name),
            ).rowcount
            == 1,
            "stage commit",
        )


def _load(c, name, cache):
    if name not in cache:
        return c.execute("select data from contexts where stage=?", (name,)).fetchone()[
            0
        ]
    return None


def _context(name, raw, cache):
    if raw is not None:
        ctx = _thaw(raw)
        check(ctx["stage"] == name, "context mismatch")
        cache.clear()
        cache[name] = ctx
    return cache[name]


def _seal(root, c, m, name, cache, advance):
    """One reducer reads this stage once. No global DB lock across the callback."""
    with locked(root / "seal.lock") as leader:
        if not leader:
            return False
        try:
            with _txn(root, c, m):
                s = _current(c)
                if s["stage"] != name or s["state"] != "running":
                    return True
                check(s["done"] == s["n"], "unfinished stage")
                raw = _load(c, name, cache)
                rows = c.execute(
                    "select i,spec,result from work where stage=? order by i", (name,)
                ).fetchall()
            ctx = _context(name, raw, cache)
            check(len(rows) == s["n"], "stage length")
            jobs, values = [], []
            for j, (i, spec, value) in enumerate(rows):
                check(i == j and value is not None, "missing result")
                jobs.append(_thaw(spec))
                values.append(_thaw(value))
            del rows
            upcoming = advance(root, m, ctx, jobs, values, s["cost"])
            plan = None if upcoming is None else _plan(*upcoming, m)
            with _txn(root, c, m):
                check(
                    c.execute(
                        """update stages set sealed=? where stage=? and paused=0
                    and done=n and sealed is null""",
                        (time(), name),
                    ).rowcount
                    == 1,
                    "cannot seal",
                )
                if plan is not None:
                    _schedule(c, *plan)
        except Exception as exc:
            with _txn(root, c, m):
                _pause(c, name, f"advance/{type(exc).__name__}")
        else:
            print("G11_SEALED", name, flush=True)
        return True


def run(root, meta, node, models, execute, advance, workers=8, poll=2):
    """Call with this batch's pinned model. Context is shared read-only by node threads."""
    root = Path(root)
    _validate(meta)
    check(type(node) is int and 0 <= node < meta["n"], "node")
    check(
        type(workers) is int
        and 1 <= workers <= 8
        and math.isfinite(poll)
        and poll >= 0,
        "concurrency",
    )
    mount_check(root)
    lock = root / f"node-{node}.lock"
    with locked(lock) as own:
        if not own:
            raise FileExistsError("node busy")
        with locked(lock) as duplicate:
            check(not duplicate, "ineffective node lock")
        with session(root) as c, ThreadPoolExecutor(max_workers=workers) as pool:
            with _txn(root, c, meta):
                _release(c, node)
            cache, pending, finished = {}, set(), []
            name = None
            while True:
                with _txn(root, c, meta):
                    _commit(c, name, node, finished)
                    finished = []
                    s = _current(c)
                    name = s["stage"]
                    working = s["state"] == "running" and s["done"] < s["n"]
                    items = (
                        _claim(c, name, node, workers - len(pending)) if working else []
                    )
                    if working and not items and not pending:
                        _adopt(root, c, name, node, poll)
                        items = _claim(c, name, node, workers)
                    if items:
                        raw = _load(c, name, cache)
                if items:
                    try:
                        ctx = _context(name, raw, cache)
                    except Exception as exc:
                        with _txn(root, c, meta):
                            _pause(c, name, f"context/{type(exc).__name__}")
                        return "paused"
                    for item in items:
                        pending.add(pool.submit(_execute, execute, ctx, item, models))
                if pending:
                    completed, pending = wait(pending, return_when=FIRST_COMPLETED)
                    finished = [f.result() for f in completed]
                elif s["state"] != "running":
                    return s["state"]
                elif working or not _seal(root, c, meta, name, cache, advance):
                    sleep(poll)


def resume(root):
    root = Path(root)
    m = meta(root)
    with ExitStack() as stack:
        for i in range(m["n"]):
            check(stack.enter_context(locked(root / f"node-{i}.lock")), "live node")
        with session(root) as c, _txn(root, c, m):
            check(_current(c)["state"] != "final", "already sealed")
            c.execute("update stages set paused=0 where sealed is null")
            c.execute("update work set owner=null where result is null")
    return status(root)
