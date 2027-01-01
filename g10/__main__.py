"""One shared prepare, one worker per eight GPUs, no CPU post-job."""

import json
import os
import re
import sys
import traceback
from pathlib import Path

from g09.__main__ import separate
from g09.store import check

from . import queue as q


def folder():
    out = Path(os.environ["G10_OUT"])
    check(
        out.is_absolute()
        and not out.is_symlink()
        and re.fullmatch(r"g10-[a-zA-Z0-9_-]{6,80}", out.name),
        "G10_OUT",
    )
    root = out.resolve()
    check(separate(root, q.ROOT), "separate output")
    for name in ("P7_OUT", "G08_OUT", "G09_OUT", "MODELS"):
        if path := os.getenv(name):
            check(separate(root, Path(path).resolve()), "path overlap")
    return root


def main():
    os.umask(0o077)
    check(sys.version_info[:2] == (3, 11) and not sys.flags.optimize, "Python 3.11")
    cmd, *args = sys.argv[1:]
    check(len(args) == int(cmd in ("node", "prepare")), "arguments")
    if cmd == "check":
        text = sys.stdin.read(512001)
        check(q.check_report(text), "invalid report")
        print("G10_CHECKED", text.splitlines()[0])
        return
    root = folder()
    if cmd in ("node", "prepare"):
        models = Path(os.environ["MODELS"])
        check(
            models.is_absolute()
            and models.is_dir()
            and separate(models.resolve(), q.ROOT),
            "MODELS",
        )
        idx = int(args[0])
    if cmd == "prepare":
        mode = os.getenv("G09_MODE", "joint")
        check(mode in ("joint", "existing"), "G09_MODE")
        m = q.start(root, idx, nine=mode == "joint")
        q.save(root, m)
        print("G10_PREPARED", m["ver"], m["batch"], m["n"], mode)
    elif cmd == "node":
        from parallel7.backend import engines

        q.dispatch(root, idx, engines)
    elif cmd == "status":
        print(
            "G10_STATUS", json.dumps(q.status(root, q.read_meta(root)), sort_keys=True)
        )
    elif cmd == "report":
        m = q.read_meta(root)
        if q.old_state(root, m)[0] == "seal":
            from g09 import fleet

            fleet.finish_pending(root / "g09")
        q.save(root, m)
        text = (root / "LATEST.txt").read_text()
        check(q.check_report(text), "invalid report")
        sys.stdout.write(text)
    elif cmd == "resume":
        q.resume(root, q.read_meta(root))
        print("G10_RESUMED")
    else:
        raise ValueError("command")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        frames = traceback.extract_tb(e.__traceback__)
        bits = [
            f"{Path(t.filename).name}+{t.lineno}"
            for t in frames
            if Path(t.filename).is_relative_to(q.ROOT)
        ]
        print("G10_ERROR", type(e).__name__, *bits[-6:], file=sys.stderr)
        sys.exit(1)
