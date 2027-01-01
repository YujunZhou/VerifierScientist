"""Only prepare and node are required. No collection, retry loop or wall-time cutoff."""

import json
import os
import re
import sys
import traceback
from pathlib import Path
from time import monotonic

from g07.episode import require

from . import fleet, native


def separate(a, b):
    return not (a.is_relative_to(b) or b.is_relative_to(a))


def folder():
    out = Path(os.environ["G09_OUT"])
    require(
        out.is_absolute()
        and not out.is_symlink()
        and re.fullmatch(r"g09-[a-zA-Z0-9_-]{6,80}", out.name),
        "G09_OUT",
    )
    root = out.resolve()
    require(separate(root, fleet.ROOT), "separate output")
    for key in ("P7_OUT", "G08_OUT", "MODELS"):
        if value := os.environ.get(key):
            require(separate(root, Path(value).resolve()), "stores overlap")
    return root


def dispatch(root, node, open_models, poll=2):
    meta = fleet.get_meta(root)
    begin = monotonic()
    count = 0
    ok = False
    try:
        with fleet.node_lock(root, meta, node):
            state = fleet.finish_pending(root)
            require(state["phase"] != "paused", "paused")
            if state["phase"] != "done":
                require(native.prepare() == meta["source"], "native source")
                with open_models("mix") as models:
                    print("G09_READY", node, meta["version"], flush=True)
                    count = fleet.cycle(root, meta, node, models, poll=poll)
            require(fleet.status(root)["phase"] == "done", "unfinished")
            print("G09_DONE", node, fleet.report_path(root).name, flush=True)
            # Keep a second copy in standard output on the first node.
            if node == 0:
                print(fleet.read_report(root), end="", flush=True)
            ok = True
    finally:
        print(
            "G09_NODE",
            node,
            "ok" if ok else "failed",
            count if ok else "-",
            round(monotonic() - begin, 3),
            flush=True,
        )


def main():
    os.umask(0o077)
    require(sys.version_info[:2] == (3, 11) and not sys.flags.optimize, "Python 3.11")
    cmd, *args = sys.argv[1:]
    require(len(args) == int(cmd in ("prepare", "node")), "arguments")
    if cmd == "check":
        text = sys.stdin.read(128001)
        require(len(text) <= 128000 and fleet.check_report(text), "invalid report")
        print("G09_CHECKED", text.splitlines()[0])
        return
    root = folder()
    if cmd in ("prepare", "node"):
        folder_models = Path(os.environ["MODELS"])
        require(
            folder_models.is_absolute()
            and folder_models.is_dir()
            and separate(folder_models.resolve(), fleet.ROOT),
            "MODELS",
        )
        idx = int(args[0])
    if cmd == "prepare":
        require(not root.exists() and 1 <= idx <= 5, "fresh output and 1..5 nodes")
        meta = fleet.start(root, idx, native.prepare())
        print("G09_PREPARED", meta["version"], meta["job"], meta["nodes"])
    elif cmd == "node":
        from parallel7.backend import engines

        dispatch(root, idx, engines)
    elif cmd == "status":
        print("G09_STATUS", json.dumps(fleet.status(root), sort_keys=True))
    elif cmd == "report":
        print(fleet.read_report(root), end="")
    elif cmd == "resume":
        fleet.resume(root)
        print("G09_RESUMED")
    else:
        raise ValueError("invalid command")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        trace = traceback.extract_tb(exc.__traceback__)
        bits = [
            Path(t.filename).name + "+" + str(t.lineno)
            for t in trace
            if Path(t.filename).is_relative_to(fleet.ROOT)
        ]
        print("G09_ERROR", type(exc).__name__, *bits[-6:], file=sys.stderr)
        sys.exit(1)
