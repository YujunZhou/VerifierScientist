"""每台节点启动一次。汇总前从逐组结果独立重建决策。"""

import os
import re
import sys
import tempfile
import traceback
from collections import Counter
from pathlib import Path
from time import time

from g07.episode import require
from parallel7 import native

from . import design as d
from . import fleet as q
from . import report


def separate(a, b):
    return not (a.is_relative_to(b) or b.is_relative_to(a))


def folder():
    p = Path(os.environ["G08_OUT"])
    require(
        p.is_absolute()
        and re.fullmatch(r"g08-[a-zA-Z0-9_-]{6,80}", p.name)
        and not p.is_symlink(),
        "invalid output",
    )
    root = p.resolve()
    require(separate(root, q.ROOT), "private output outside checkout")
    if old := os.environ.get("P7_OUT"):
        require(separate(root, Path(old).resolve()), "overlap with P7_OUT")
    return root


def dispatch(root, node, open_models, run=None, poll=8):
    meta = q.get_meta(root)
    require(
        type(node) is int
        and 0 <= node < meta["nodes"]
        and not (root / "end").exists()
        and not (root / "halt").exists(),
        "inactive node",
    )
    start = time()
    q.put(root / "started" / str(node), [meta["job"], node, start])
    q.put(root / "start", start, optional=True)
    tally = Counter()
    phase = "setup"
    status = "failed"
    try:
        require(native.prepare() == meta["source"], "different source")
        with open_models("mix") as engines:
            if engines is not None:
                from .tasks import check_lengths

                check_lengths(engines.small.tokenizer)
                check_lengths(engines.large.tokenizer)
            q.put(root / "ready" / str(node), 1)
            phase = "active"
            print("G08_READY", node, flush=True)
            q.cycle(root, meta, node, engines, run, poll, tally)
            phase = "exit"
        require(not (root / "halt").exists(), "halted")
        status = "ok"
    except BaseException as exc:
        if phase != "setup":
            q.put(root / "halt", [node, phase, "technical"], optional=True)
        print("G08_FAIL", node, phase, type(exc).__name__, flush=True)
        raise
    finally:
        end = time()
        seconds = max(0, round(end - start))
        q.put(
            root / "closed" / str(node),
            {
                "node": node,
                "job": meta["job"],
                "start": start,
                "end": end,
                "seconds": seconds,
                "phase": phase,
                "status": status,
                "n": tally[node],
            },
        )
        print("G08_NODE", node, status, tally[node], seconds, flush=True)
    if (root / "halt").exists():
        raise RuntimeError("G08_HALTED")


def save_once(file, result):
    with tempfile.NamedTemporaryFile(
        dir=file.parent, prefix=".report-", mode="w", delete=False
    ) as stream:
        temp = Path(stream.name)
        stream.write(result)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temp, file)
    except FileExistsError:
        require(not file.is_symlink() and file.read_text() == result, "report changed")
    finally:
        temp.unlink()
    print(result, end="")


def salvage(root):
    """Offline diagnostic after scheduler-confirmed exit. No invented receipts."""
    meta = q.get_meta(root)
    started, ready, closed = (
        q.names(root / tag) for tag in ("started", "ready", "closed")
    )
    require(
        closed < started and ready <= started <= set(map(str, range(meta["nodes"]))),
        "missing receipt required",
    )
    for node in started:
        job, i, t = q.read(root / "started" / node)
        require(job == meta["job"] and i == int(node) and t > 0, "invalid start")
    count = 0
    while (root / str(count) / "snapshot").exists():
        count += 1
    history, rows, _ = q.materialize(root, meta, count)
    require(
        all(str(owner) in ready for step in history for owner in step["owners"]),
        "owner not registered",
    )
    result = report.render(
        meta,
        history,
        rows,
        {},
        "partial",
        "missing",
        -1,
        missing=(len(started), len(started - closed)),
    )
    require(report.check(result) == ("partial", len(rows)), "salvage")
    save_once(root / "G08_SALVAGE.txt", result)


def collect(root, partial=False):
    meta = q.get_meta(root)
    receipts = q.records(root, meta)
    complete = (
        (root / "end").exists()
        and not (root / "halt").exists()
        and all(x["status"] == "ok" or x["phase"] == "setup" for x in receipts.values())
    )
    if partial:
        require(not complete, "use collect")
        count = 0
        while (root / str(count) / "snapshot").exists():
            count += 1
        require(count > 0, "no complete wave")
        state, reason = "partial", "technical"
    else:
        require(complete, "not sealed")
        end = q.read(root / "end")
        count = end["count"]
        require(end == {"count": count, "reason": "exhausted"}, "wrong terminal")
        state, reason = "closed", "exhausted"
    history, rows, pos = q.materialize(root, meta, count)
    if not partial:
        require(not any(d.plan(s, rows) for s in d.STAGES[pos:]), "skipped wave")
        waves = {x.name for x in root.iterdir() if x.name.isdigit()}
        require(waves == set(map(str, range(count))), "extra wave")
    q.accounting(root, meta, receipts, history, partial)
    elapsed = round(max(r["end"] for r in receipts.values()) - q.read(root / "start"))
    result = report.render(meta, history, rows, receipts, state, reason, elapsed)
    require(report.check(result) == (state, len(rows)), "wrong report")
    file = root / ("G08_PARTIAL.txt" if partial else "G08_REPORT.txt")
    save_once(file, result)


def status(root):
    meta = q.get_meta(root)
    print(
        "G08_STATUS",
        meta["nodes"],
        *(len(q.names(root / tag)) for tag in ("started", "ready", "closed")),
    )
    for i in range(len(d.STAGES)):
        wave = root / str(i)
        if not (wave / "plan").exists():
            break
        plan = q.read(wave / "plan")
        require(plan["stage"] in d.STAGES, "invalid stage")
        print(
            "G08_WAVE",
            i,
            plan["stage"],
            len(plan["groups"]),
            *(len(q.names(wave / sub)) for sub in ("claim", "done")),
        )
    if (root / "halt").exists():
        print("G08_HALTED", *q.read(root / "halt"))
    if (root / "end").exists():
        print("G08_STOP", q.read(root / "end")["reason"])


def main():
    os.umask(0o077)
    require(sys.version_info[:2] == (3, 11) and not sys.flags.optimize, "Python 3.11")
    cmd, *args = sys.argv[1:]
    require(len(args) == int(cmd in ("prepare", "node")), "arguments")
    if cmd == "check":
        text = sys.stdin.read(100001)
        require(text.isascii() and len(text) <= 100000, "invalid report")
        print("G08_CHECKED", q.version(), *report.check(text))
        return
    root = folder()
    if cmd in ("prepare", "node"):
        model = Path(os.environ["MODELS"])
        require(model.is_absolute() and model.is_dir(), "invalid MODELS")
        model = model.resolve(strict=True)
        require(
            separate(root, model) and separate(model, q.ROOT), "separate model store"
        )
        value = int(args[0])
    if cmd == "prepare":
        require(1 <= value <= 25 and not root.exists(), "new output and 1..25 nodes")
        meta = q.start(root, value, native.prepare())
        print("G08_PREPARED", meta["version"], meta["nodes"])
    elif cmd == "node":
        from parallel7.backend import engines

        dispatch(root, value, engines)
    elif cmd in ("collect", "partial"):
        collect(root, cmd == "partial")
    elif cmd == "salvage":
        salvage(root)
    elif cmd == "status":
        status(root)
    else:
        raise ValueError("invalid command")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        # 模型或数据异常可能携带原文，只显示类型与本仓库代码位置。
        trace = traceback.extract_tb(exc.__traceback__)
        bits = [
            Path(t.filename).name + "+" + str(t.lineno)
            for t in trace
            if Path(t.filename).is_relative_to(q.ROOT)
        ]
        print("G08_ERROR", type(exc).__name__, *bits[-5:], file=sys.stderr)
        sys.exit(1)
