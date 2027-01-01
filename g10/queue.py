"""One rollback-journal store, coarse claims, per-stage aggregates and crash-safe ownership."""

from __future__ import annotations

import json
import os
import zlib
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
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

from . import plan, programs

ROOT = Path(__file__).resolve().parents[1]


def version():
    return digest((ROOT / "g10/SHA256SUMS").read_bytes())[:16]


def freeze(value):
    raw = zlib.compress(pack(value), 1)
    return digest(raw).encode() + raw


def thaw(b):
    check(digest(b[64:]).encode() == b[:64], "damaged record")
    return json.loads(zlib.decompress(b[64:]))


def put(c, k, v):
    c.execute("insert or replace into kv values(?,?)", (k, freeze(v)))


def get(c, k):
    return thaw(c.execute("select value from kv where name=?", (k,)).fetchone()[0])


def schedule(c, stage, jobs):
    check(jobs and len(set(map(pack, jobs))) == len(jobs), "plan")
    c.execute("insert into stages values(?,?,0,0,0,?,0)", (stage, len(jobs), time()))
    c.executemany(
        "insert into work(stage,id,spec,router) values(?,?,?,?)",
        ((stage, i, freeze(j), j["router"]) for i, j in enumerate(jobs)),
    )
    put(c, "sum/" + stage, {})
    put(c, "cost/" + stage, {})


def start(root, n, nine=True):
    from g09 import fleet, native

    from . import ha, worlds

    check(type(n) is int and 1 <= n <= 25 and not root.exists(), "fresh path, 1..25")
    mount_check(root.parent)
    root.mkdir(mode=0o700)
    data = root / "data"
    data.mkdir()
    meta = {
        "ver": version(),
        "batch": os.urandom(16).hex(),
        "n": n,
        "nine": nine,
        "ha": ha.prepare(),
        "worlds": worlds.prepare(data),
    }
    if nine:
        meta["old"] = fleet.start(root / "g09", min(n, 5), native.prepare())
    with locked(root / "db.lock", wait=True):
        c = connect(root, create=True)
        try:
            with c:
                c.execute("create table kv(name text primary key,value blob)")
                c.execute(
                    "create table stages(stage text primary key,n int,done int,errors int,paused int,started real,ended real)"
                )
                c.execute(
                    "create table work(stage text,id int,spec blob,router int,owner int,result blob,primary key(stage,id)) without rowid"
                )
                c.execute(
                    "create index pending on work(stage,owner,id) where result is null"
                )
                put(c, "meta", meta)
                put(c, "gate", {})
                put(c, "locked", False)
                put(c, "probe", 0)
                put(c, "load", {})
                for key, seq in plan.initial().items():
                    if key in ("WD", "RD", "U0"):
                        sample = (
                            [j for j in seq if j["obj"] == 0]
                            if key == "U0"
                            else [j for j in seq if j["flow"] < plan.WIDTH[key[0]] // 2]
                        )
                        ids = set(map(pack, sample))
                        schedule(c, key[0] + "0", sample)
                        put(c, key[0] + "/rest", [j for j in seq if pack(j) not in ids])
                    else:
                        schedule(c, key, seq)
        finally:
            c.close()
    publish(root / "READY", freeze(meta))
    return meta


def read_meta(root):
    mount_check(root)
    m = thaw((root / "READY").read_bytes())
    check(m["ver"] == version(), "version")
    return m


@contextmanager
def txn(root, c, m):
    with locked(root / "db.lock", wait=True), c:
        check(get(c, "meta") == m, "batch")
        yield


def stages(c):
    return {
        s: {
            "n": n,
            "done": d,
            "errors": e,
            "paused": p,
            "seconds": round((end or time()) - t, 2),
        }
        for s, n, d, e, p, t, end in c.execute("select * from stages order by rowid")
    }


def one(c, key, router):
    return thaw(
        c.execute(
            "select result from work where stage=? and id=?",
            (key, plan.TEAMS.index(router)),
        ).fetchone()[0]
    )


def records(c, src, team, kind):
    out = []
    for name in ("0", "D") if kind == "D" else ("C",):
        for job, result in c.execute(
            "select spec,result from work where stage=? and router=? order by id",
            (src + name, team),
        ):
            j = thaw(job)
            if j["router"] == team:
                out.append(
                    {
                        "source": src,
                        "team": team,
                        "flow": j["flow"],
                        "obj": j["obj"],
                        "state": j["state"],
                        "rows": thaw(result),
                    }
                )
    return out


def context(c, j):
    s, t, mod = j["src"], j["router"], j["module"]
    if mod == "draft":
        return {"records": records(c, s, t, "D")}
    if mod == "revise":
        return {
            "records": records(c, s, t, "C"),
            "initial": one(c, s + "d", t),
            "discovery": records(c, s, t, "D"),
        }
    if mod == "C":
        return {"own": one(c, s + "d", t)}
    if mod in ("D", "H0", "U0"):
        return {}
    out = {}
    for name, source in [("own", s), ("other", "W" if s in ("R", "H") else "R")]:
        if source in "WR" and source in get(c, "gate"):
            value = one(c, source + "v", t)
            out[name] = {k: v for k, v in value.items() if not k.startswith("_")}
    return out


def advance(c, key):
    """Called once, in same transaction as the last paired result."""
    src, step = key
    c.execute("update stages set ended=? where stage=?", (time(), key))

    def proposals(mod):
        return [plan.job(src, mod, 0, t) for t in plan.TEAMS]

    if step == "0" and src != "H":
        schedule(c, src + "D", get(c, src + "/rest"))
    if src in "WR":
        if step == "D":
            schedule(c, src + "d", proposals("draft"))
        elif step == "d":
            schedule(c, src + "C", plan.band(src, "C"))
        elif step == "C":
            schedule(c, src + "v", proposals("revise"))
        elif step == "v":
            g = get(c, "gate")
            g[src] = {str(t): one(c, key, t)["_gate"] for t in plan.TEAMS}
            put(c, "gate", g)
    allst = stages(c)

    def done(k):
        return k in allst and allst[k]["done"] == allst[k]["n"]

    if done("H0") and done("Wv") and "HH" not in allst:
        schedule(c, "HH", plan.extension("H"))
    if done("UD") and done("Rv") and "U1" not in allst:
        schedule(c, "U1", plan.extension("U"))
    if set(get(c, "gate")) == {"R", "W"} and not get(c, "locked"):
        for source, by_team in get(c, "gate").items():
            # A cheap pilot adds an independent identifier/order check, never cuts a promised test.
            pilot = get(c, "cost/" + source + "0")
            fast = pilot["ms"] < pilot["positions"] * 8 * 3600
            for stage, items in programs.after(
                source, {int(k): v for k, v in by_team.items()}, fast
            ).items():
                schedule(c, stage, items)
        put(c, "locked", True)


def abandoned(c, root, node):
    for (i,) in list(
        c.execute(
            "select distinct owner from work where result is null and owner is not null"
        )
    ):
        if i == node:
            continue
        with locked(root / f"node-{i}.lock") as free:
            if free:
                c.execute(
                    "update work set owner=null where owner=? and result is null", (i,)
                )


def claim(c, node, preferred, limit):
    """Prefer the requested source, while keeping the short proposal stages moving."""
    q = """select w.stage,w.id,w.spec from work w where stage=? and result is null and owner is null
         order by id limit ?"""
    ready = [s for s, r in stages(c).items() if not r["paused"] and r["done"] < r["n"]]
    order = sorted(
        ready, key=lambda s: (s[1] not in "dv", s[1] != "0", s[0] != preferred)
    )
    claims = []
    cache = {}
    for s in order:
        if not limit:
            break
        for k, i, raw in list(c.execute(q, (s, limit))):
            job = thaw(raw)
            cache_key = k, job["router"]
            if cache_key not in cache:
                cache[cache_key] = context(c, job)
            claims.append((k, i, job, cache[cache_key]))
            c.execute("update work set owner=? where stage=? and id=?", (node, k, i))
            limit -= 1
    return claims


def execute(item, models, root):
    t = monotonic()
    k, i, j, ctx = item
    try:
        result, cost = programs.execute(j, ctx, models, root / "data")
        check(
            all(
                type(cost[v]) is int and cost[v] >= 0
                for v in ("calls", "prompt", "generated", "cut")
            ),
            "cost",
        )
        return (
            k,
            i,
            j,
            result,
            {
                **cost,
                "ms": round((monotonic() - t) * 1000),
                "positions": 0 if k[1] in "dv" else len(result) * 2,
            },
            None,
        )
    except Exception as exc:  # noqa: BLE001
        import traceback

        frames = traceback.extract_tb(exc.__traceback__)
        trace = [
            f"{Path(x.filename).name}+{x.lineno}"
            for x in frames
            if Path(x.filename).is_relative_to(ROOT)
        ]
        print("G10_FAULT", k, i, type(exc).__name__, *trace[-5:], flush=True)
        return (
            k,
            i,
            j,
            None,
            {"ms": round((monotonic() - t) * 1000)},
            type(exc).__name__,
        )


def commit(c, node, finished):
    if not finished:
        return
    c.execute("savepoint results")
    try:
        _commit(c, node, finished)
    except (ValueError, KeyError, IndexError, TypeError, AssertionError) as exc:
        c.execute("rollback to results")
        # Never accept a row producing a malformed aggregate. Retain the exact
        # uncommitted set for an explicit recovery instead of an infinite loop.
        print(
            "G10_COMMIT_FAULT",
            type(exc).__name__,
            *sorted({x[0] for x in finished}),
            flush=True,
        )
        _commit(
            c,
            node,
            [(k, i, j, None, cost, "invalid") for k, i, j, r, cost, e in finished],
        )
    c.execute("release results")


def _commit(c, node, finished):
    from . import summary

    if not finished:
        return
    dirty = {}
    load = get(c, "load")
    counters = load.setdefault(str(node), {"jobs": 0, "fail_ms": 0, "peak_ms": 0})
    for k, i, j, result, cost, error in finished:
        entry = c.execute(
            "select owner,result is null from work where stage=? and id=?", (k, i)
        ).fetchone()
        check(entry == (node, 1), "lost claim")
        if error:
            counters["fail_ms"] += cost.get("ms", 0)
            c.execute("update work set owner=null where stage=? and id=?", (k, i))
            c.execute(
                "update stages set errors=errors+1,paused=1,ended=? where stage=?",
                (time(), k),
            )
            continue
        counters["jobs"] += 1
        counters["peak_ms"] = max(counters["peak_ms"], cost["ms"])
        if k not in dirty:
            dirty[k] = (get(c, "sum/" + k), get(c, "cost/" + k))
        stats, counts = dirty[k]
        for label, value in cost.items():
            counts[label] = counts.get(label, 0) + value
        if k[1] in "dv":
            row = result.get("_stats", {})
            check(all(type(x) is int for x in row.values()), "stats")
            stats[str(j["router"])] = row
        else:
            g = get(c, "gate").get(j["src"], {}).get(str(j["router"]), {})
            summary.add(stats, dict(j, best=g.get("best", "D")), result)
        c.execute(
            "update work set result=? where stage=? and id=?", (freeze(result), k, i)
        )
        c.execute("update stages set done=done+1 where stage=?", (k,))
    put(c, "load", load)
    for k, (stats, cost) in dirty.items():
        put(c, "sum/" + k, stats)
        put(c, "cost/" + k, cost)
        if c.execute("select n=done from stages where stage=?", (k,)).fetchone()[0]:
            advance(c, k)


def terminal(state):
    if all(r["done"] == r["n"] for r in state.values()):
        return "final"
    if all(r["paused"] or r["done"] == r["n"] for r in state.values()):
        return "partial"
    return "running"


def cycle(root, m, node, models, poll=3, workers=8):
    """Caller owns node lock. Never adopt claims by elapsed time."""
    preferred = programs.preferred(node, m["n"], m["nine"])
    birth = monotonic()
    lock_ms = 0
    pending = set()
    finished = []
    with session(root) as c, ThreadPoolExecutor(max_workers=workers) as pool:
        with txn(root, c, m):
            c.execute(
                "update work set owner=null where owner=? and result is null", (node,)
            )
        while True:
            tick = monotonic()
            with txn(root, c, m):
                lock_ms += round(1000 * (monotonic() - tick))
                commit(c, node, finished)
                snapshot = stages(c)
                phase = terminal(snapshot)
                ready = (
                    claim(c, node, preferred, workers - len(pending))
                    if phase == "running"
                    else []
                )
                if (
                    not ready
                    and not pending
                    and phase == "running"
                    and abs(time() - get(c, "probe")) >= max(0.1, 4 * poll)
                ):
                    put(c, "probe", time())
                    abandoned(c, root, node)
                    ready = claim(c, node, preferred, workers)
                closed = {
                    k for k, *_ in finished if snapshot[k]["done"] == snapshot[k]["n"]
                }
                finished = []
            for item in ready:
                pending.add(pool.submit(execute, item, models, root))
            if closed:
                print("G10_SEALED", *sorted(closed), flush=True)
                save(root, m)
            if pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                finished = [f.result() for f in done]
            elif phase != "running":
                print(
                    "G10_WORKER",
                    node,
                    "lock_ms",
                    lock_ms,
                    "wall_ms",
                    round((monotonic() - birth) * 1000),
                    flush=True,
                )
                return phase
            else:
                sleep(poll)


def old_state(root, m, *, report=False):
    from g09 import fleet

    if not m["nine"]:
        return "skip", ""
    try:
        path = root / "g09"
        check(fleet.get_meta(path) == m["old"], "old batch")
        info = fleet.status(path)
        old = info["phase"]
        embedded = ""
        if report and old in ("paused", "done") and info["sealed"]:
            embedded = fleet.read_report(path)
            check(fleet.check_report(embedded), "old report")
        return old, embedded
    except Exception as exc:  # noqa: BLE001
        print("G09_ISOLATED", type(exc).__name__, flush=True)
        return "error", ""


def status(root, m):
    with session(root) as c, txn(root, c, m):
        state = stages(c)
        result = {"g10": terminal(state), "stages": state, "gate": get(c, "gate")}
    if m["nine"]:
        result["g09"] = old_state(root, m)[0]
    return result


def _fields(data):
    import re

    check(
        all(
            re.fullmatch(r"[a-zA-Z0-9_]+", k)
            and (type(v) is int or (type(v) is str and re.fullmatch("[a-zA-Z]+", v)))
            for k, v in data.items()
        ),
        "counter",
    )
    return " ".join(f"{k}={v}" for k, v in sorted(data.items()))


def _lines(root, m):
    from . import summary

    with session(root) as c, txn(root, c, m):
        state = stages(c)
        gate = get(c, "gate")
        load = get(c, "load")
        totals = {k: get(c, "cost/" + k) for k in state}
        completed = {
            k: get(c, "sum/" + k) for k, r in state.items() if r["done"] == r["n"]
        }
    phase = terminal(state)
    old, embedded = old_state(root, m, report=True)
    if old in ("paused", "error") and phase == "final":
        phase = "partial"
    if old in ("work", "seal"):
        phase = "running"
    lines = [
        f"G10_FLEET version={m['ver']} batch={m['batch']} nodes={m['n']} state={phase} g09={old} sealed={len(completed)} stages={len(state)}"
    ]
    check(
        sum(d["jobs"] for d in load.values()) == sum(v["done"] for v in state.values()),
        "node totals",
    )
    for key in ("jobs", "fail_ms", "peak_ms"):
        lines.append(
            "G10_LOAD "
            + key
            + "="
            + ",".join(str(load.get(str(i), {}).get(key, 0)) for i in range(m["n"]))
        )
    for src, teams in sorted(gate.items()):
        for t, fields in sorted(teams.items()):
            lines.append(f"G10_GATE {src}{t} " + _fields(fields))
    for k, r in state.items():
        cost = {
            **dict.fromkeys(
                ("calls", "prompt", "generated", "cut", "ms", "positions"), 0
            ),
            **totals[k],
        }
        lines.append(
            f"G10_STAGE {k} {r['done']}/{r['n']} faults={r['errors']} paused={r['paused']} seconds={max(0, r['seconds'])} "
            + _fields(cost)
        )
        if k not in completed:
            continue
        if k[1] in "dv":
            for team, counts in sorted(completed[k].items()):
                lines.append(f"G10_RULE {k} {team} " + _fields(counts))
        else:
            lines.extend(summary.render(k, completed[k]))
    lines.extend(embedded.splitlines())
    return lines, phase


def check_report(text):
    import re

    from g09 import fleet

    lines = text.removesuffix("\n").split("\n")
    if (
        len(lines) < 6
        or len(text) > 512000
        or not text.partition("G09_FLEET ")[0].isascii()
    ):
        return False
    match = re.fullmatch(
        r"G10_FLEET version=([a-f0-9]{16}) batch=[a-f0-9]{32} nodes=([1-9]|1[0-9]|2[0-5]) state=(running|partial|final) g09=(skip|work|seal|paused|done|error) sealed=([0-9]{1,2}) stages=([0-9]{1,2})",
        lines[0],
    )
    if not match or match[1] != version():
        return False
    if lines[-1] != "G10_SHA256 " + digest(("\n".join(lines[:-1]) + "\n").encode()):
        return False
    sealed = 0
    keys = set()
    for x in lines:
        if not x.startswith("G10_STAGE "):
            continue
        tag = re.fullmatch(
            r"G10_STAGE ([WRHU][a-zA-Z01]) (\d{1,5})/(\d{1,5}) faults=\d+ paused=([01]) seconds=[0-9.]+ (?:\w+=\d+ ){5}\w+=\d+",
            x,
        )
        if (
            not tag
            or tag[1] in keys
            or not 0 <= int(tag[2]) <= int(tag[3])
            or int(tag[3]) < 1
        ):
            return False
        keys.add(tag[1])
        sealed += int(tag[2] == tag[3])
    if (
        not {"W0", "R0", "H0", "U0"} <= keys
        or len(keys) != int(match[6])
        or sealed != int(match[5])
    ):
        return False
    if match[3] == "final":
        from .accounting import complete

        if not complete(lines[:-1]):
            return False
        if match[4] not in ("skip", "done") or sealed != len(keys):
            return False
        if (
            not {
                "WD",
                "RD",
                "Wv",
                "Rv",
                "WM",
                "RM",
                "HH",
                "UD",
                "U1",
                "Wd",
                "Rd",
                "WC",
                "RC",
            }
            <= keys
        ):
            return False
    old = [i for i, x in enumerate(lines) if x.startswith("G09_FLEET ")]
    if not old:
        return match[4] != "done"
    return (
        len(old) == 1
        and match[4] in ("paused", "done")
        and ("state=final " in lines[old[0]]) == (match[4] == "done")
        and fleet.check_report("\n".join(lines[old[0] : -1]))
    )


def save(root, m, *, emit=False):
    # Serialize writers to avoid stale snapshots overwriting a newer final report.
    with locked(root / "report.lock", wait=True):
        lines, phase = _lines(root, m)
        data = ("\n".join(lines) + "\n").encode()
        data += f"G10_SHA256 {digest(data)}\n".encode()
        check(check_report(data.decode()), "report")
        path = root / "LATEST.txt"
        if not path.exists() or path.read_bytes() != data:
            publish(path, data)
        if emit and phase != "running":
            marker = root / "printed"
            sha = digest(data).encode()
            if not marker.exists() or marker.read_bytes() != sha:
                print(data.decode(), end="", flush=True)
                publish(marker, sha)
        return phase


def resume(root, m):
    from contextlib import ExitStack

    from g09 import fleet

    with ExitStack() as stack:
        for i in range(m["n"]):
            check(stack.enter_context(locked(root / f"node-{i}.lock")), "live node")
        if m["nine"] and status(root, m)["g09"] == "paused":
            fleet.resume(root / "g09")
        with session(root) as c, txn(root, c, m):
            c.execute("update stages set paused=0,ended=0 where paused=1")
            c.execute("update work set owner=null where result is null")
    save(root, m)


def run_old(root, m, i, models, poll):
    from g09 import fleet, native

    try:
        check(native.prepare() == m["old"]["source"], "old input")
        fleet.cycle(root / "g09", m["old"], i, models, poll=poll)
    except FileExistsError:
        return False
    except Exception as exc:  # noqa: BLE001
        # A failed original node must not prevent the independent G10 panel.
        print("G09_FAULT", i, type(exc).__name__, flush=True)
        return False
    return True


def dispatch(root, i, open_models, poll=3):
    from . import ha, worlds

    m = read_meta(root)
    check(type(i) is int and 0 <= i < m["n"], "node")
    lock = root / f"node-{i}.lock"
    with locked(lock) as own:
        if not own:
            raise FileExistsError("node busy")
        with locked(lock) as duplicate:
            check(not duplicate, "ineffective lock")
        s = status(root, m)
        old_pending = s.get("g09") in ("work", "seal")
        if s["g10"] == "running" or old_pending:
            check(
                ha.prepare() == m["ha"] and worlds.verify(root / "data") == m["worlds"],
                "input",
            )
            with open_models("mix") as models:
                print("G10_READY", i, m["ver"], flush=True)
                primary = m["nine"] and i < m["old"]["nodes"]
                if primary and old_pending:
                    run_old(root, m, i, models, poll)
                cycle(root, m, i, models, poll)
                if old_pending and status(root, m)["g09"] in ("work", "seal"):
                    # A late survivor can occupy a vacant G09 slot, never a live one.
                    for slot in range(m["old"]["nodes"]):
                        if run_old(root, m, slot, models, poll):
                            break
                        if status(root, m)["g09"] not in ("work", "seal"):
                            break
        phase = save(root, m, emit=True)
        print("G10_EXIT", i, phase, flush=True)
        check(phase != "partial", "incomplete")
        if phase == "running":
            from g09 import fleet

            live = False
            for slot in range(m["old"]["nodes"]):
                with locked(fleet._node_path(root / "g09", slot)) as free:
                    if not free:
                        live = True
            check(live or status(root, m)["g09"] == "done", "unfinished G09")
