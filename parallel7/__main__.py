"""One allocation per node. Reconstruct all decisions before reporting."""

from pathlib import Path
import os, re, sys, traceback
from time import time
from g07.episode import require
from . import design as d, fleet as q, native, report


def folder():
    p = Path(os.environ["P7_OUT"])
    require(
        p.is_absolute()
        and re.fullmatch(r"p7-[a-zA-Z0-9_-]{6,80}", p.name)
        and not p.is_symlink(),
        "invalid output",
    )
    root = p.resolve()
    require(not root.is_relative_to(q.ROOT), "private output outside checkout")
    return root


def dispatch(root, node, open_models, run=d.execute):
    meta = q.get_meta(root)
    require(
        0 <= node < meta["nodes"]
        and not (root / "end").exists()
        and not (root / "halt").exists(),
        "inactive node",
    )
    start = time()
    q.put(root / "started" / str(node), [meta["job"], node, start])
    q.put(root / "start", start, optional=True)
    count = 0
    phase = "setup"
    status = "failed"
    try:
        require(native.prepare() == meta["source"], "different source")
        with open_models("mix") as engines:
            phase = "active"
            q.put(root / "ready" / str(node), 1)
            print("P7_READY", node, flush=True)
            count = q.cycle(root, meta, node, engines, run)
            phase = "exit"
        status = "ok"
    except BaseException as e:
        if phase != "setup":
            q.put(root / "halt", [node, phase, "technical"], optional=True)
        trace = traceback.extract_tb(e.__traceback__)
        bits = [
            Path(t.filename).name + "+" + str(t.lineno)
            for t in trace
            if Path(t.filename).is_relative_to(q.ROOT)
        ]
        print("P7_FAIL", node, phase, type(e).__name__, *bits[-5:], flush=True)
        raise
    finally:
        end = time()
        q.put(
            root / "closed" / str(node),
            dict(
                node=node,
                job=meta["job"],
                start=start,
                end=end,
                seconds=max(0, round(end - start)),
                phase=phase,
                status=status,
                n=count,
            ),
        )
        print("P7_NODE", node, status, count, round(end - start), flush=True)
    if (root / "halt").exists():
        print("P7_HALTED", flush=True)


def collect(root, partial=False):
    meta = q.get_meta(root)
    receipts = q.records(root, meta)
    if partial:
        require(
            (root / "halt").exists()
            or not (root / "end").exists()
            or any(a["status"] != "ok" for a in receipts.values()),
            "use collect",
        )
        count = 0
        while (root / str(count) / "snapshot").exists():
            q.read(root / str(count) / "snapshot")
            count += 1
        require(count > 0, "no complete wave")
        reason = "technical"
    else:
        require((root / "end").exists() and not (root / "halt").exists(), "not sealed")
        end = q.read(root / "end")
        count, reason = end["count"], end["reason"]
        require(count > 0 and reason in ("exhausted", "window"), "wrong terminal")
        require(
            all(
                x["status"] == "ok" or x["phase"] == "setup" for x in receipts.values()
            ),
            "unverified owners",
        )
    history, rows, pos = q.materialize(root, meta, count)
    owners = {node for h in history for node in h["owners"]}
    require(owners <= set(receipts), "missing receipt")
    if not partial:
        require(all(receipts[x]["status"] == "ok" for x in owners), "unverified nodes")
        nxt = next((s for s in d.STAGES[pos:] if d.plan(s, rows, meta["side"])), None)
        require(
            nxt == end.get("next") and (nxt is None) == (reason == "exhausted"),
            "branch",
        )
        require(sum(x["n"] for x in receipts.values()) == len(rows), "node accounting")
    elapsed = round(max(r["end"] for r in receipts.values()) - q.read(root / "start"))
    result = report.render(
        meta,
        history,
        rows,
        receipts,
        "partial" if partial else "closed",
        reason,
        elapsed,
    )
    report.check(result)
    file = root / ("P7_PARTIAL.txt" if partial else "P7_REPORT.txt")
    if file.exists():
        require(file.read_text() == result, "report changed")
    else:
        from g07.__main__ import write_once

        write_once(file, result)
    print(result, end="")


def status(root):
    meta = q.get_meta(root)
    print(
        "P7_STATUS",
        meta["nodes"],
        *(
            sum(x.name.isdigit() for x in (root / tag).iterdir())
            for tag in ("started", "ready", "closed")
        ),
    )
    for i in range(len(d.STAGES)):
        wave = root / str(i)
        if not (wave / "plan").exists():
            break
        plan = q.read(wave / "plan")
        print(
            "P7_WAVE",
            i,
            plan["stage"],
            len(plan["groups"]),
            *(
                sum(f.name.isdigit() for f in (wave / sub).iterdir())
                for sub in ("claim", "done")
            ),
            plan["eta"],
        )
    if (root / "halt").exists():
        print("P7_HALTED", *q.read(root / "halt"))
    if (root / "end").exists():
        print("P7_STOP", q.read(root / "end")["reason"])


def main():
    os.umask(0o077)
    require(sys.version_info[:2] == (3, 11) and not sys.flags.optimize, "Python 3.11")
    cmd, *args = sys.argv[1:]
    require(len(args) == int(cmd in ("prepare", "node")), "arguments")
    if cmd == "test":
        print("P7_TEST", q.version(), native.health(), len(d.plan("pilot", {})))
        return
    if cmd == "check":
        print("P7_CHECKED", q.version(), *report.check(sys.stdin.read(50001)))
        return
    root = folder()
    if cmd in ("prepare", "node"):
        model = Path(os.environ["MODELS"]).resolve(strict=True)
        require(
            not root.is_relative_to(model) and not model.is_relative_to(root),
            "separate model store",
        )
    if cmd == "prepare":
        require(args[0] in ("side", "full"), "full or side")
        side = args[0] == "side"
        meta = q.start(root, side, 24 if side else 25, native.prepare())
        print("P7_PREPARED", meta["version"], args[0], meta["nodes"])
    elif cmd == "node":
        from .backend import engines

        dispatch(root, int(args[0]), engines)
    elif cmd in ("collect", "partial"):
        collect(root, cmd == "partial")
    elif cmd == "status":
        status(root)
    else:
        raise ValueError("invalid command")


if __name__ == "__main__":
    main()
