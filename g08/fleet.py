"""共享目录上的一次性领取与整轮封存。只对技术性停滞设保护。"""

import os
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from hashlib import sha256
from time import monotonic, sleep, time

from g07.episode import require
from parallel7.fleet import ROOT, digest, put, read

from . import design as d

STALL_SECONDS = 2400


def version():
    return sha256((ROOT / "g08/SHA256SUMS").read_bytes()).hexdigest()[:16]


def start(root, nodes, source_fp):
    require(type(nodes) is int and 1 <= nodes <= 25, "allocation")
    meta = {
        "nodes": nodes,
        "version": version(),
        "source": source_fp,
        "job": os.urandom(16).hex(),
    }
    root.mkdir(mode=0o700)
    for name in ("started", "closed", "ready"):
        (root / name).mkdir()
    put(root / "config", meta)
    advance(root, meta, [], {})
    return meta


def get_meta(root):
    meta = read(root / "config")
    require(meta["version"] == version(), "revision changed")
    require(type(meta["nodes"]) is int and 1 <= meta["nodes"] <= 25, "allocation")
    return meta


def specification(meta, stage, todo, rows):
    keys = set(todo)
    groups = d.packs(stage, todo)
    require(
        keys
        and len(keys) == len(todo)
        and keys.isdisjoint(rows)
        and all(groups)
        and Counter(k for group in groups for k in group) == Counter(keys),
        "invalid partition",
    )
    feedback = d.feedback(stage, rows)
    stamp = digest([meta, stage, groups, feedback])
    return {"stage": stage, "groups": groups, "feedback": feedback, "stamp": stamp}


def advance(root, meta, history, rows):
    pos = d.STAGES.index(history[-1]["stage"]) + 1 if history else 0
    for stage in d.STAGES[pos:]:
        todo = d.plan(stage, rows)
        if todo:
            spec = specification(meta, stage, todo, rows)
            folder = root / str(len(history))
            folder.mkdir()
            for tag in ("claim", "done"):
                (folder / tag).mkdir()
            put(folder / "plan", spec)
            return
    put(root / "end", {"count": len(history), "reason": "exhausted"})


def names(directory):
    return {f.name for f in directory.iterdir() if not f.name.startswith(".")}


def block(folder, spec, i, nodes):
    owner = read(folder / "claim" / str(i))
    require(type(owner) is int and 0 <= owner < nodes, "owner")
    token, index, who, values = read(folder / "done" / str(i))
    require(
        token == spec["stamp"]
        and type(index) is int
        and index == i
        and type(who) is int
        and who == owner
        and type(values) is list
        and len(values) == len(spec["groups"][i]),
        "block identity",
    )
    return owner, values


def sealed(root, meta, index, rows):
    folder = root / str(index)
    spec = read(folder / "plan")
    stage = spec["stage"]
    expected = specification(meta, stage, d.plan(stage, rows), rows)
    require(digest(spec) == digest(expected), "wrong plan or feedback")
    groups = expected["groups"]
    ids = set(map(str, range(len(groups))))
    for tag in ("claim", "done"):
        require(names(folder / tag) == ids, "incomplete")
    counts = Counter()
    for i, group in enumerate(groups):
        owner, values = block(folder, spec, i, meta["nodes"])
        counts[owner] += len(values)
        for key, row in zip(group, values, strict=True):
            d.validate_row(key, row)
            rows[key] = row
    seconds = read(folder / "seconds")
    require(type(seconds) is int and seconds > 0, "stage seconds")
    return {
        "stage": stage,
        "n": sum(counts.values()),
        "seconds": seconds,
        "owners": sorted(counts),
        "counts": {str(j): n for j, n in counts.items()},
    }


def work(root, meta, index, node, models, run, tally):
    folder = root / str(index)
    spec = read(folder / "plan")
    groups = spec["groups"]
    token = spec["stamp"]
    feedback = spec["feedback"]
    require(
        digest([meta, spec["stage"], groups, feedback]) == token,
        "invalid plan or feedback",
    )
    put(folder / "opened", time(), optional=True)
    cursor = node * len(groups) // meta["nodes"]
    queue = iter((cursor + i) % len(groups) for i in range(len(groups)))
    last = monotonic()
    with ThreadPoolExecutor(max_workers=16) as pool:
        pending = {}
        parcels = {}
        try:
            while True:
                while len(pending) < 16 and not (root / "halt").exists():
                    for i in queue:
                        path = folder / "claim" / str(i)
                        if not path.exists() and put(path, node, optional=True):
                            break
                    else:
                        break
                    parcels[i] = []
                    for k in groups[i]:
                        f = pool.submit(run, models, tuple(k), feedback)
                        parcels[i].append(f)
                        pending[f] = i
                if not pending:
                    break
                done = wait(pending, timeout=30, return_when=FIRST_COMPLETED).done
                if done:
                    last = monotonic()
                elif monotonic() - last > STALL_SECONDS:
                    raise TimeoutError("worker stalled")
                for f in done:
                    i = pending.pop(f)
                    f.result()
                    if all(task not in pending for task in parcels[i]):
                        values = [a.result() for a in parcels.pop(i)]
                        for key, row in zip(groups[i], values, strict=True):
                            d.validate_row(tuple(key), row)
                        put(folder / "done" / str(i), [token, i, node, values])
                        tally[node] += len(values)
        except BaseException:
            put(root / "halt", [index, node, "worker"], optional=True)
            for f in pending:
                f.cancel()
            raise


def promote(root, meta, i):
    folder = root / str(i)
    put(folder / "seconds", max(1, round(time() - read(folder / "opened"))))
    history, rows = [], {}
    if i:
        history, kv = read(root / str(i - 1) / "snapshot")
        rows = {tuple(k): v for k, v in kv}
    history.append(sealed(root, meta, i, rows))
    put(folder / "snapshot", [history, list(rows.items())])
    advance(root, meta, history, rows)
    return history[-1]


def cycle(root, meta, node, models, run=None, poll=8, tally=None):
    if tally is None:
        tally = Counter()
    i = 0
    observed = monotonic()
    while not (root / "halt").exists() and not (root / "end").exists():
        folder = root / str(i)
        if not (folder / "plan").exists():
            if monotonic() - observed > STALL_SECONDS:
                put(root / "halt", [i, node, "plan_stalled"], optional=True)
                break
            sleep(poll)
            continue
        observed = monotonic()
        if (folder / "snapshot").exists():
            i += 1
            continue
        tasks = len(read(folder / "plan")["groups"])
        work(root, meta, i, node, models, run or d.execute, tally)
        last = -1
        changed = monotonic()
        while not (root / "end").exists() and not (root / "halt").exists():
            if (root / str(i + 1) / "plan").exists():
                break
            n = sum(f.name.isdigit() for f in (folder / "done").iterdir())
            if n != last:
                last, changed = n, monotonic()
            if monotonic() - changed > STALL_SECONDS:
                put(root / "halt", [i, node, "idle"], optional=True)
                break
            if (
                n == tasks
                and not (folder / "advance").exists()
                and put(folder / "advance", node, optional=True)
            ):
                info = promote(root, meta, i)
                print(
                    "G08_STEP", i, info["stage"], info["n"], info["seconds"], flush=True
                )
                break
            sleep(poll)
        observed = monotonic()
        i += 1
    return tally[node]


def materialize(root, meta, count):
    require(type(count) is int and 0 < count <= len(d.STAGES), "bad wave count")
    history, rows = [], {}
    pos = 0
    for i in range(count):
        spec = read(root / str(i) / "plan")
        while pos < len(d.STAGES) and d.STAGES[pos] != spec["stage"]:
            require(not d.plan(d.STAGES[pos], rows), "skipped wave")
            pos += 1
        require(pos < len(d.STAGES), "bad stage order")
        history.append(sealed(root, meta, i, rows))
        require(
            digest(read(root / str(i) / "snapshot"))
            == digest([history, list(rows.items())]),
            "wrong snapshot",
        )
        pos += 1
    return history, rows, pos


def records(root, meta):
    started, ready, closed = (
        names(root / tag) for tag in ("started", "ready", "closed")
    )
    require(started == closed and started, "missing node receipt")
    require(ready <= started <= set(map(str, range(meta["nodes"]))), "unknown node")
    receipts = {}
    for j in sorted(map(int, started)):
        a = read(root / "closed" / str(j))
        require(
            type(a) is dict
            and set(a)
            == {"node", "job", "start", "end", "seconds", "phase", "status", "n"},
            "invalid receipt",
        )
        require(
            a["job"] == meta["job"] and type(a["node"]) is int and a["node"] == j,
            "node mismatch",
        )
        require(
            digest(read(root / "started" / str(j)))
            == digest([meta["job"], j, a["start"]])
            and type(a["n"]) is int
            and a["n"] >= 0
            and type(a["start"]) in (int, float)
            and type(a["end"]) in (int, float)
            and 0 < a["start"] <= a["end"]
            and type(a["seconds"]) is int
            and a["seconds"] == round(a["end"] - a["start"]),
            "node timing or count",
        )
        if str(j) in ready:
            flag = read(root / "ready" / str(j))
            require(
                type(flag) is int
                and flag == 1
                and (a["phase"], a["status"])
                in {
                    ("exit", "ok"),
                    ("exit", "failed"),
                    ("active", "failed"),
                },
                "node state",
            )
        else:
            require(
                (a["phase"], a["status"], a["n"]) == ("setup", "failed", 0),
                "missing ready",
            )
        receipts[j] = a
    require(
        read(root / "start") in {a["start"] for a in receipts.values()}, "bad start"
    )
    return receipts


def accounting(root, meta, receipts, history, partial):
    counts = Counter()
    for h in history:
        counts.update({int(j): n for j, n in h["counts"].items()})
    # 失败时已落盘的尾轮小组也计入节点回执，但不进入结果。
    tail = root / str(len(history))
    if partial and (tail / "plan").exists():
        spec = read(tail / "plan")
        for name in names(tail / "done"):
            owner, values = block(tail, spec, int(name), meta["nodes"])
            counts[owner] += len(values)
    require(counts.keys() <= receipts.keys(), "missing receipt")
    require(all(a["n"] == counts[j] for j, a in receipts.items()), "node accounting")
