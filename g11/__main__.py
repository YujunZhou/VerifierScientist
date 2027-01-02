"""Frozen sweeps run in separate processes from veRL."""

import json
import os
from pathlib import Path
import sys
from time import monotonic
import traceback
from g09.store import check, digest
from g09.__main__ import separate
from . import backend, protocol as p, queue, stages

ROOT = Path(__file__).resolve().parents[1]


def version():
    return digest((ROOT / "g11/SHA256SUMS").read_bytes())[:16]


def folder():
    root = Path(os.environ["G11_OUT"])
    check(
        root.is_absolute()
        and not root.is_symlink()
        and root.parent.is_dir()
        and separate(root.resolve(), ROOT),
        "new output outside repository",
    )
    root = root.resolve()
    for key in ("MODELS", "G10_OUT", "G09_OUT", "G08_OUT", "P7_OUT"):
        if os.getenv(key):
            q = Path(os.environ[key]).resolve()
            check(
                separate(root, q) and separate(root.with_name(root.name + "-rq4"), q),
                "overlapping stores",
            )
    return root


def main():
    check(sys.version_info[:2] == (3, 11) and not sys.flags.optimize, "Python 3.11")
    cmd, *args = sys.argv[1:]
    check(len(args) == int(cmd in ("prepare", "node", "sweep")), "arguments")
    if cmd == "plan":
        print(
            "G11",
            version(),
            "scenarios",
            len(p.CASES),
            "families",
            len(p.ASSIGN),
            "methods",
            len(p.METHODS),
            "streams",
            p.WAVES,
        )
        for s in backend.SIZES:
            m = backend.spec(s)
            print(
                backend.NAMES[s],
                m["revision"],
                sum(x[0] for x in m["files"].values()),
                "bytes",
            )
        return
    if cmd == "check":
        print("G11_CHECKED", stages.check_text(sys.stdin.buffer.read(), version()))
        return
    size = os.environ.get("SIZE", "")
    check(size in backend.SIZES, "SIZE 4 or 9")
    if cmd in ("fetch", "verify"):
        if cmd == "fetch":
            backend.fetch(size)
        print("G11_VERIFIED", backend.verify(size))
        return
    root = folder()
    if cmd == "prepare":
        n = int(args[0])
        check(
            1 <= n <= 25
            and not root.exists()
            and not root.with_name(root.name + "-rq4").exists(),
            "fresh output",
        )
        meta = dict(
            ver=version(),
            batch=os.urandom(16).hex(),
            size=size,
            n=n,
            source=p.setup(),
            fp=backend.verify(size),
        )
        queue.start(root, meta, *p.first(size))
        print("G11_PREPARED", size, n, meta["ver"], meta["batch"])
        return
    meta = queue.meta(root)
    check(meta["size"] == size and meta["ver"] == version(), "batch mismatch")
    if cmd == "status":
        print("G11_STATUS", json.dumps(queue.status(root), sort_keys=True))
    elif cmd == "resume":
        print("G11_RESUMED", queue.resume(root)["stage"])
    elif cmd == "resume-training":
        from . import sweep

        sweep.resume(root, meta)
    elif cmd == "sweep":
        from . import sweep

        sweep.run(root, meta, int(args[0]))
    elif cmd == "node":
        node = int(args[0])
        check(0 <= node < meta["n"], "node range")
        state = queue.status(root)["state"]
        check(state != "paused", "paused")
        t = monotonic()
        if state != "final":
            check(meta["source"] == p.setup(), "source changed")
            with backend.engines(size, meta["fp"]) as models:
                print("G11_READY", node, size, flush=True)
                state = queue.run(root, meta, node, models, p.execute, stages.advance)
        check(state == "final", "unfinished")
        stages.check_text((root / "LATEST.txt").read_bytes(), version())
        print("G11_DONE", node, size, round(monotonic() - t, 2))
    else:
        raise ValueError("action")


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except Exception as e:
        parts = [
            f"{Path(t.filename).name}+{t.lineno}"
            for t in traceback.extract_tb(e.__traceback__)
            if Path(t.filename).is_relative_to(ROOT)
        ]
        print("G11_ERROR", type(e).__name__, *parts[-8:], file=sys.stderr)
        sys.exit(1)
