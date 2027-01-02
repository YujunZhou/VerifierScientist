"""One adaptive job graph, two homogeneous model sizes, no external inference."""

import json
import os
import sys
import time
import traceback
from pathlib import Path
from importlib.metadata import version as installed
from g09.store import check, digest, publish
from g09.__main__ import separate
from g11 import backend
from . import plan as q, report, fleet, train, serving, evaluate

ROOT = Path(__file__).resolve().parents[1]


def version():
    return digest((ROOT / "g13/SHA256SUMS").read_bytes())[:16]


def folder():
    root = Path(os.environ["G13_ROOT"])
    check(
        root.is_absolute() and not root.is_symlink() and root.parent.is_dir(),
        "shared output parent",
    )
    root = root.resolve()
    check(separate(root, ROOT), "outside repository")
    for key in ("MODELS", "G12_ROOT", "G11_ROOT", "G10_OUT", "G09_OUT"):
        if os.getenv(key):
            check(separate(root, Path(os.environ[key]).resolve()), "overlapping output")
    return root


def dispatch(job, root, fp, devices):
    s, f, m = job["size"], job["fold"], job["method"]
    if m == "base":
        with serving.pool(s, fp, devices) as models:
            return evaluate.base(s, f, models)
    hints = {}
    if m in q.CANDIDATES:
        reference = fleet.result(root, q.name(s, f, "base"))
        hints = evaluate.hints_for(m, reference)
        if not any(hints.values()):
            # Every proposal fell back to the original prompts. Never spend
            # another training run or claim an independent measurement.
            baseline = fleet.result(root, q.name(s, f, "grpo"))["views"]["main"]
            return evaluate.attach(
                dict(views=dict(main=baseline, bare=baseline), cost={"shared_grpo": 1}),
                m,
                reference,
            )
    policy, cost = train.trained(root, job, fp, devices, hints)
    with serving.pool(s, fp, devices, policy) as models:
        value = evaluate.trained(s, f, models, hints)
    for key, count in cost.items():
        value["cost"][key] = value["cost"].get(key, 0) + count
    if m in q.CANDIDATES:
        return evaluate.attach(value, m, reference)
    return value


def execute(job, root, meta, devices):
    start = time.monotonic()
    print("G13_START", job["id"], flush=True)
    try:
        s = job["size"]
        fp = backend.verify(s)
        check(fp == meta["fp"][s], "weight mismatch")
        value = dispatch(job, root, fp, devices)
        prior = value["cost"].get("train_seconds", 0) if value["cost"].get("reused_train") else 0
        value["cost"]["seconds"] = round(time.monotonic() - start + prior, 3)
        # Do not allow a malformed result to poison later report renders.
        report.render(meta, q.selected(meta), {job["id"]: value}, "running")
    except Exception:
        publish(root / f"private-{job['id']}-{time.time_ns()}.log", traceback.format_exc().encode())
        print("G13_ERROR", job["id"], flush=True)
        raise
    print("G13_DONE", job["id"], value["cost"]["seconds"], flush=True)
    return value


def main():
    check(sys.version_info[:2] == (3, 11) and not sys.flags.optimize, "use Python 3.11")
    cmd, *args = sys.argv[1:]
    check(len(args) == int(cmd in ("node", "prepare")), "arguments")
    ver = version()
    if cmd == "plan":
        print("G13", ver, json.dumps(q.preview(os.environ), sort_keys=True))
        return
    if cmd == "check":
        print(report.check_text(sys.stdin.buffer.read(), ver))
        return
    if cmd == "fetch":
        for size in q.scope(os.environ)["sizes"]:
            backend.fetch(size)
            print("G13_FETCHED", size, backend.verify(size)["revision"])
        return
    root = folder()
    if cmd in ("prepare", "node"):
        check(installed("verl") == "0.8.0", "veRL 0.8.0")
        q.audit()
    if cmd == "prepare":
        check(not root.exists(), "new batch required")
        n = int(args[0])
        check(1 <= n <= 25, "node count")
        spec = q.scope(os.environ)
        meta = dict(
            scope=spec,
            n=n,
            version=ver,
            batch=os.urandom(16).hex(),
            source=q.p.setup(),
            fp={s: backend.verify(s) for s in spec["sizes"]},
        )
        fleet.prepare(root, meta, q.selected(meta))
        print("G13_READY", ver, meta["batch"], n, spec)
        return
    meta = fleet.metadata(root)
    check(meta["version"] == ver, "wrong snapshot")
    if cmd == "status":
        print("G13_STATUS", json.dumps(fleet.status(root), sort_keys=True))
    elif cmd == "resume":
        print("G13_RESUME", fleet.resume(root)["state"])
    elif cmd == "node":
        node = int(args[0])
        check(q.p.setup() == meta["source"], "different task version")
        devices = backend.b._devices()
        state = fleet.run(
            root, node, lambda job: execute(job, root, meta, devices), report.render, version=ver
        )
        print("G13_RELEASE", node, state, flush=True)
        if state == "paused":
            raise SystemExit(2)
    else:
        raise ValueError("command")


if __name__ == "__main__":
    main()
