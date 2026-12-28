"""At most one phase advances. No network, cluster scheduler, model updates or old-batch writes."""

import argparse
import fcntl
import json
import os
import re
import socket
import sys
import time
from pathlib import Path

import flow43
import policy44
import report44
import run04 as run
import study44 as suite
from sources_g02 import check

files = run.files
STANDBY = 180


def run_id():
    token = os.environ.get("WAVE_ID", "")
    check(re.fullmatch("[0-9a-f]{24}", token), "fresh shared ID required")
    return token


def initial(root):
    session = files.read(root / "SESSION.json")
    check(session["id"] == run_id(), "wrong dispatch")
    return session["plan"]


def host():
    return files.digest(socket.gethostname())[:24]


def active(root):
    history = {}
    plan = initial(root)
    while True:
        phase, why = policy44.route(history)
        check(phase not in history, "cycle")
        decision = root / f"{phase}.decision"
        if phase == "done" or not decision.exists():
            return phase, why, plan
        record = files.read(decision)
        check(record["parent"] == files.digest(plan) and record["phase"] == phase, "chain")
        history[phase] = record["evidence"]
        check(list(policy44.route(history)) == record["next"], "decision drift")
        child = record["plan"]
        check(
            all(
                child[k] == v
                for k, v in plan.items()
                if k not in ("scope", "grid", "structure", "created", "batch")
            ),
            "lineage",
        )
        plan = child


def begin(root, models, nodes):
    token = run_id()
    check(1 <= nodes <= 10 and models.is_absolute() and models.is_dir(), "local weights or nodes")
    check(root.is_absolute() and not root.exists() and not root.is_symlink(), "new directory")
    for parent in (
        run.REPO,
        models,
        *(Path(os.environ[k]) for k in ("CHAIN_OUT", "SOURCE_OUT") if os.environ.get(k)),
    ):
        check(not root.resolve().is_relative_to(parent.resolve()), "nested directory")
    check(
        not any(
            any((p / key).exists() for key in ("batch.json", "SESSION.json", "READY.json"))
            for p in root.resolve().parents
        ),
        "nested batch",
    )
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    args = argparse.Namespace(mode="prepare", scope="screen", models=models, out=root / "screen", nodes=nodes)
    with run.pp.quiet():
        run.prepare(args, suite=suite)
    plan = files.read(root / "screen" / "batch.json")
    flow43.devices(run.reopen(root / "screen", suite=suite)[1])
    files.write_once(root / "SESSION.json", {"id": token, "plan": plan})
    print("WAVE_READY", "screen", nodes, plan["batch"], flush=True)


def payload(root, phase, plan):
    base = root / phase
    check(not base.is_symlink(), "linked queue")
    value = run.reopen(base, suite=suite)
    check(value[0] == plan and plan["scope"] == phase, "changed plan")
    return value


def preview(root):
    phase, why, p = active(root)
    print("WAVE_STATUS", phase, why, p["nodes"], flush=True)
    if phase != "done":
        plan, _, _, jobs = payload(root, phase, p)
        run.status(root / phase, plan, jobs)


def digest_stage(base):
    return files.digest(
        {
            str(f.relative_to(base)): files.digest(files.read(f))
            for kind in ("blocks", "receipts", "attempts", "claims")
            for f in sorted((base / kind).rglob("*.json"))
        }
    )


def sealed(base, p, rows, jobs):
    check(not (base / "PAUSE").exists() and not os.listdir(base / "halt"), "halted")
    check(
        set(os.listdir(base / "claims")) == set(jobs) == {f.stem for f in (base / "blocks").glob("*.json")},
        "incomplete",
    )
    blocks = {}
    for name, j in jobs.items():
        b = files.read(base / "blocks" / (name + ".json"))
        suite.check_block(b, p, rows, name, j)
        blocks[name] = b
    meta = run.ledger.reconcile(base, p, blocks)
    check(
        meta["status"] == "complete" and meta["missing_receipts"] == meta["failed_attempts"] == 0, "receipts"
    )
    for f in (base / "receipts").glob("*.json"):
        r = files.read(f)
        check(r["stage"] == "closed" and r["verified"] and r["grammar"] == {"4": 6, "9": 2}, "receipt stage")
    return meta, {k: b["data"] for k, b in blocks.items()}


def history_for(root, phase):
    history = {}
    while True:
        key, _ = policy44.route(history)
        if key == phase:
            return history
        check(key != "done" and key not in history, "history order")
        history[key] = files.read(root / f"{key}.decision")["evidence"]


def prior(root, phase, rows):
    required = {"guide": ("screen",), "timing": ("screen", "guide")}.get(phase, ())
    out = []
    for name in required:
        d = files.read(root / f"{name}.decision")
        base = root / name
        check(d["snapshot"] == digest_stage(base), "control changes")
        jobs = suite.grid(rows, name)
        items = {k: files.read(base / "blocks" / (k + ".json"))["data"] for k in jobs}
        out.extend(policy44.flatten(jobs, items))
    return out


def check_history(root, phase):
    for key in history_for(root, phase):
        base = root / key
        check(
            not (base / "PAUSE").exists()
            and not os.listdir(base / "halt")
            and files.read(root / f"{key}.decision")["snapshot"] == digest_stage(base),
            "prior phase invalid",
        )


def _evidence(base, plan, meta, rows, records):
    if hasattr(suite, "phase_evidence"):
        return suite.phase_evidence(base, plan, meta, records)
    return policy44.evidence(rows, records)


def advance(root, phase, p, rows, jobs):
    # Exclusive lock held. All previous workers released their shared lock after writing receipts.
    base = root / phase
    if (root / f"{phase}.decision").exists():
        return
    check_history(root, phase)
    meta, data = sealed(base, p, rows, jobs)
    records = list(policy44.flatten(jobs, data))
    evidence = _evidence(base, p, meta, rows, records)
    history = history_for(root, phase)
    history[phase] = evidence
    nxt, why = policy44.route(history)
    report = report44.make(phase, p, meta, records, jobs, data, evidence, nxt, why, prior(root, phase, rows))
    record = {
        "phase": phase,
        "parent": files.digest(p),
        "evidence": evidence,
        "next": [nxt, why],
        "report": report,
        "snapshot": digest_stage(base),
        "plan": p,
    }
    if nxt != "done":
        keys, _, _, _ = suite.inventory(nxt)
        check(all(keys[k] == p[k] for k in keys if k not in ("scope", "structure", "grid")), "release drift")
        child = dict(p, **keys, batch=run.secrets.token_hex(12), created=time.time())
        intent = base / "next.json"
        if not intent.exists():
            files.write_once(intent, child)
        intended = files.read(intent)
        check(
            all(intended[k] == v for k, v in child.items() if k not in ("created", "batch")),
            "changed transition",
        )
        child = intended
        if not (root / nxt).exists():
            staging = base / ("pending-" + run.secrets.token_hex(8))
            run.initialize(staging, child)
            staging.rename(root / nxt)
        check(
            files.read(root / nxt / "batch.json") == child
            and not any(
                os.listdir(root / nxt / k)
                for k in ("attempts", "receipts", "claims", "blocks", "retired", "halt")
            ),
            "unpublished child was used",
        )
        record["plan"] = child
    files.write_once(root / f"{phase}.decision", record)
    print(report, flush=True)
    if nxt != "done":
        print("WAVE_READY", nxt, p["nodes"], record["plan"]["batch"], flush=True)
    else:
        finish(root, echo=False)


def pause(base):
    (base / "PAUSE").touch(mode=0o600)


def execute_node(base, index, values):
    p, v, rows, jobs = values
    check(p["versions"] == run.versions(), "version drift")
    ids = flow43.devices(v)
    errors = []

    def watch(fn):
        def protected(*args):
            try:
                return fn(*args)
            except Exception as exc:
                pause(base)
                if hasattr(exc, "safe44"):
                    errors.append(exc.safe44)
                raise

        return protected

    try:
        with flow43.config(v, p):
            ok = run.run_node(
                base, index, ids, p, v, rows, jobs, handlers=(watch(suite.execute), watch(suite.check_block))
            )
        check(ok, "worker failure")
    finally:
        for item in errors[:8]:
            print("WAVE_FAULT", json.dumps(item, separators=(",", ":")), flush=True)


def close_or_wait(root, phase, values, *, wait=STANDBY):
    base = root / phase
    p, _, rows, jobs = values
    end = time.monotonic() + wait
    while not (root / f"{phase}.decision").exists():
        check(not (base / "PAUSE").exists() and not os.listdir(base / "halt"), "halted")
        with (base / "run.lock").open("r+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                if (root / f"{phase}.decision").exists():
                    return True
                try:
                    advance(root, phase, p, rows, jobs)
                except Exception:
                    pause(base)
                    raise
                return True
        if time.monotonic() >= end:
            return False
        time.sleep(1)
    return True


def node(root, index):
    phase, _, p = active(root)
    check(0 <= index < p["nodes"], "node index")
    with (
        run.fleet.locked(root / f"slot-{index:02}.lock", True),
        run.fleet.locked(root / f"host-{host()}.lock", True),
    ):
        while True:
            phase, _, p = active(root)
            if phase == "done":
                return
            base = root / phase
            check_history(root, phase)
            values = payload(root, phase, p)
            with (base / "run.lock").open("r+") as lock:
                fcntl.flock(lock, fcntl.LOCK_SH)
                if (root / f"{phase}.decision").exists():
                    continue
                check(not (base / "PAUSE").exists() and not os.listdir(base / "halt"), "halted")
                if run.queue.available(base, values[3]):
                    (base / f"start-{index}").touch(mode=0o600, exist_ok=False)
                    try:
                        execute_node(base, index, values)
                    except Exception:
                        pause(base)
                        raise
            if not close_or_wait(root, phase, values, wait=getattr(suite, "BARRIER_SECONDS", STANDBY)):
                print("WAVE_RELEASE", phase, index, flush=True)
                return


def finish(root, echo=True):
    phase, why, _p = active(root)
    check(phase == "done", "not done")
    history = history_for(root, phase)
    reports = []
    prev = initial(root)
    for key in history:
        base = root / key
        d = files.read(root / f"{key}.decision")
        plan, _, rows, jobs = payload(root, key, prev)
        check(d["snapshot"] == digest_stage(base), "post-seal change")
        meta, data = sealed(base, plan, rows, jobs)
        records = list(policy44.flatten(jobs, data))
        ev = _evidence(base, plan, meta, rows, records)
        check(
            ev == d["evidence"]
            and report44.make(key, plan, meta, records, jobs, data, ev, *d["next"], prior(root, key, rows))
            == d["report"],
            "changed report",
        )
        reports.append(d["report"])
        prev = d["plan"]
    if echo:
        print("\n".join(reports), flush=True)
    print("WAVE_DONE", why, flush=True)


def resume_transition(root):
    phase, _, p = active(root)
    if phase == "done":
        return finish(root)
    base = root / phase
    with run.fleet.locked(base / "run.lock", True):
        check(not (root / f"{phase}.decision").exists(), "already advanced")
        plan, v, rows, jobs = payload(root, phase, p)
        flow43.devices(v)
        sealed(base, plan, rows, jobs)
        advance(root, phase, plan, rows, jobs)
    node(root, 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("first", "node", "status", "finish", "plan", "transition"))
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    try:
        check((args.command == "node") == (args.index is not None), "index only with node")
        if args.command == "plan":
            for phase in suite.DESIGN:
                p, _, _, _ = suite.inventory(phase)
                print(phase, p["structure"])
            return
        root = Path(os.environ["WAVE_OUT"])
        check(root.is_absolute() and not root.is_symlink(), "absolute wave directory")
        if args.command == "first":
            begin(root, Path(os.environ["MODELS"]), int(os.environ.get("NODES", "10")))
            node(root, 0)
        elif args.command == "transition":
            resume_transition(root)
        elif args.command == "node":
            check(args.index > 0, "first owns node zero")
            node(root, args.index)
        elif args.command == "finish":
            finish(root)
        else:
            preview(root)
    except Exception as exc:  # noqa: BLE001 - never expose model output or paths
        print("WAVE_INCOMPLETE", args.command, run.diagnostic(exc), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
