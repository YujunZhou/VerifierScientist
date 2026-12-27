"""One diagnostic allocation decides between two independent frozen experiments."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import os
import sys
import threading
import audit_source as source
import core43
import guided
import launch
import probe
import roster43
import run04 as run
import study
from sources_g02 import check

FORMAT = "G04.3"
HERE = Path(__file__).resolve().parent
files = run.files


def prior(path, batch):
    check(path.is_absolute() and path.is_file() and not path.is_symlink(), "prior path")
    with path.open(encoding="utf-8") as log:
        lines = [x.rstrip() for x in log if x.startswith(("PROBE ", "PROBE_BEGIN", "PROBE_END"))]
    check(
        3 <= len(lines) <= 40
        and lines[0] == "PROBE_BEGIN " + batch
        and lines[-1] == "PROBE_END " + batch
        and all(x.startswith("PROBE ") for x in lines[1:-1]),
        "incomplete or duplicate probe",
    )
    return [json.loads(x[6:]) for x in lines[1:-1]]


def decision(notes, failures):
    check(bool(notes), "empty probe")
    summary = notes[-1]
    count = summary.get("attempted")
    check(
        count in (8, 16) and summary.get("other_errors") == 0 and summary.get("paired_errors", 0) == 0,
        "replay error",
    )

    def pair(records, phase):
        check(
            len(records) == 2
            and all(
                r.get("phase") == phase
                and r.get("size") == s
                and r.get("client_stops") == 2
                and set(r.get("synthetic", {})) == {"tokenizer", "other_stop"}
                for r, s in zip(records, "49")
            ),
            "synthetic coverage",
        )
        return all(probe.passed(r["synthetic"]) for r in records)

    pair(notes[:2], "original")
    original = notes[2 : 2 + count]
    order = probe.order(failures)
    check(
        len(original) == count
        and len(order) == 16
        and all(
            x.get("phase") == "original"
            and x.get("module") == order[j][:2]
            and x.get("index") == j + 1
            and x.get("status") in ("mismatch", "not_reproduced")
            for j, x in enumerate(original)
        ),
        "replay identity",
    )
    bad = [x for x in original if x["status"] == "mismatch"]
    check(
        summary.get("mismatches") == len(bad)
        and summary.get("witnesses") == sum(probe.evidence(x) for x in bad),
        "bad count",
    )
    rest = notes[2 + count : -1]
    if not rest:
        check(not bad and count == 16, "missing candidate")
        return "plain"
    stress = pair(rest[:2], "aligned")
    trials = rest[2:]
    check(
        len(trials) == len(bad)
        and all(
            t.get("phase") == "aligned"
            and t.get("index") == b["index"]
            and t.get("size") == b["size"] in ("4", "9")
            and t.get("status") not in ("other_error", None)
            for t, b in zip(trials, bad)
        ),
        "paired identity",
    )
    check(
        summary.get("stress_ok") is stress
        and summary.get("paired_valid") == sum(t["status"] == "ok" for t in trials)
        and summary.get("paired_errors") == 0,
        "candidate count",
    )

    def complete(b):
        key = {"tokenizer": "other", "other_stop": "tokenizer"}.get(b["last"])
        return (
            probe.evidence(b)
            and b.get("raw_class") == "unclosed"
            and b.get("at_budget") is False
            and key
            and b["masks"].get(key) == "open_allowed"
        )

    if (
        bad
        and stress
        and all(complete(b) for b in bad)
        and all(t["status"] == "ok" and t.get("finish") == "stop" for t in trials)
    ):
        return "core"
    return "plain"


def check_target(dest, old, models):
    check(dest.is_absolute() and not dest.is_symlink() and not dest.exists(), "new run required")
    p = dest.resolve()
    for x in (old, models, run.REPO):
        check(not p.is_relative_to(x.resolve()) and not x.resolve().is_relative_to(p), "nested run")
    check(not any((x / "batch.json").exists() for x in p.parents), "nested batch")


def inventory(scope):
    check(scope in ("core", "plain"), "scope")
    keys, v, rows, _ = launch.inventory("all")
    check(all(keys[k] == x for k, x in source.PINS.items()), "old code drift")
    if scope == "core":
        jobs = core43.grid(rows)
        design = study.summary(jobs)
        check(
            (len(jobs), design["terminal_slots"], design["max_terminal_slots"]) == (216, 1880, 2328),
            "core panel",
        )
    else:
        jobs = roster43.grid(rows)
        design = dict(
            blocks=len(jobs),
            modules={s: sum(j[0] == s for j in jobs.values()) for s in ("L4", "L9")},
            terminal_slots=2 * len(jobs),
            devices={"4": 6, "9": 2},
        )
        check(design["modules"] == {"L4": 56, "L9": 56} and len(jobs) == 112, "roster panel")

    def pin(folder):
        return hashlib.sha256((folder / "SHA256SUMS").read_bytes()).hexdigest()

    keys.update(
        format=FORMAT,
        scope=scope,
        structure=design,
        series_pack=keys["pack"],
        pack=pin(HERE),
        audit_pack=pin(HERE.parent / "audit042"),
        grid=files.digest(jobs),
    )
    return keys, v, rows, jobs


def pilot(jobs):
    # Fixed before any responses. Two blocks per stratum, both Router sizes.
    slots = [
        ("A4", "PF"),
        ("A4", "TD"),
        ("D4", "PD"),
        ("D4", "TF"),
        ("E4", "TF"),
        ("E4", "TD"),
        ("F4", "PF"),
        ("F9", "PD"),
    ]
    todo = {}
    for side, layer in slots:
        k = min(n for n, (s, t, _) in jobs.items() if s == side and t.startswith(layer))
        todo[k] = jobs[k]
    check(len(todo) == 8, "pilot")
    return todo


def verified(render):
    def format_report(meta, rows, jobs, data):
        check(
            meta["status"] == "complete" and meta["failed_attempts"] == meta["missing_receipts"] == 0,
            "receipts incomplete",
        )
        return render(meta, rows, jobs, data)

    return format_report


def suite(scope):
    if scope == "core":
        return SimpleNamespace(
            FORMAT=FORMAT,
            inventory=inventory,
            execute=study.execute,
            check_block=study.check_block,
            render=verified(core43.render),
        )
    check(scope == "plain", "scope")
    return SimpleNamespace(
        FORMAT=FORMAT,
        inventory=inventory,
        execute=roster43.execute,
        check_block=roster43.check_block,
        render=verified(roster43.render),
    )


def create(root, scope, models, nodes):
    args = SimpleNamespace(mode="prepare", scope=scope, models=models, nodes=nodes, out=root)
    with run.pp.quiet():
        run.prepare(args, suite=suite(scope))
    return run.reopen(root, suite=suite(scope))


def devices(v):
    ids = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")]
    check(len(set(ids)) == len(ids) == 8 and all(ids), "eight distinct devices")
    v.servers._devices({"base": ids})
    return ids


def config(v, p):
    if p["scope"] == "plain":
        return nullcontext()
    paths = {}
    for s in "49":
        path = guided.dm._folder(Path(p["model_root"]), s)
        stops = v.model._inspect(path)[2] if s == "4" else guided.dm._inspect9(v.model, path)[2]
        stops = stops | {v.model._tokenizer(path).eos_token_id}
        check(len(stops) == 2 and None not in stops, "stop ids")
        paths[str(path)] = frozenset(stops)
    check(len(set(paths.values())) == 1, "stop drift")
    return probe.aligned(paths)


def pilot_ok(counts):
    return all(counts[s][0] > 0 and counts[s][1] == 0 for s in "49")


def execute_group(root, index, payload, screen=False):
    p, v, rows, jobs = payload
    check(p["versions"] == run.versions(), "version drift")
    ids = devices(v)
    methods = suite(p["scope"])
    sample = pilot(jobs) if screen else jobs
    counts = {s: [0, 0] for s in "49"}
    lock = threading.Lock()
    faults = []

    def tap(size, call):
        def watch(messages, **opts):
            x = call(messages, **opts)
            if "anyOf" in (opts.get("json_schema") or {}):
                with lock:
                    counts[size][int(x["finish_reason"] != "eos")] += 1
            return x

        return watch

    def execute(v, meters, rows, job):
        try:
            if screen:
                for s, m in meters.items():
                    m.generate = tap(s, m.generate)
            return methods.execute(v, meters, rows, job)
        except Exception as exc:
            with lock:
                faults.append(type(exc) is ValueError and str(exc) == "G04 schema mismatch")
            (root / "PAUSE").touch(mode=0o600)
            raise

    def verify(*args):
        try:
            methods.check_block(*args)
        except Exception:
            (root / "PAUSE").touch(mode=0o600)
            raise

    with config(v, p):
        ok = run.run_node(root, index, ids, p, v, rows, sample, handlers=(execute, verify))
    if not ok:
        (root / "PAUSE").touch(mode=0o600)
    if not screen:
        check(ok, "new group failed")
        return
    receipts = list((root / "receipts").glob("*.json"))
    check(len(receipts) == 1, "pilot receipt")
    receipt = files.read(receipts[0])
    check(
        receipt["verified"]
        and receipt["grammar"] == {"4": 6, "9": 2}
        and receipt["stage"] in ("closed", "module_error"),
        "pilot not verified",
    )
    blocks = {}
    for f in (root / "blocks").glob("*.json"):
        b = files.read(f)
        methods.check_block(b, p, rows, f.stem, sample[f.stem])
        blocks[f.stem] = b
    ledger = run.ledger.reconcile(root, p, blocks)
    check(ledger["attempts"] == 1 and not ledger["missing_receipts"], "pilot accounting")
    if ok:
        check(
            set(blocks) == set(sample)
            and ledger["status"] == "complete"
            and not os.listdir(root / "halt")
            and not (root / "PAUSE").exists(),
            "pilot not complete",
        )
        accepted = pilot_ok(counts)
    else:
        check(faults and all(faults) and len(faults) == len(receipt["errors"]), "non-schema fault")
        accepted = False
    print(
        "CHAIN_PILOT",
        json.dumps(
            dict(
                batch=p["batch"],
                accepted=accepted,
                completed=len(blocks),
                schema_failures=len(faults),
                router_eos_and_cut=counts,
                included=accepted,
                gpuh=ledger["recorded_process_gpu_hours"],
                usage=ledger["all_recorded_tokens"],
            ),
            separators=(",", ":"),
        ),
        flush=True,
    )
    if not accepted:
        (root / "PAUSE").touch(mode=0o600)
    return accepted


def dispatch(root, scope, models, nodes, source_batch, fingerprints):
    check(1 <= nodes <= 10 and scope in ("core", "plain"), "dispatch")
    if scope == "core":
        pilot_root = root / "core"
        payload = create(pilot_root, scope, models, nodes)
        check(payload[0]["models"] == fingerprints, "pilot weights")
        with run.fleet.locked(pilot_root / "run.lock", True):
            if not execute_group(pilot_root, 0, payload, screen=True):
                scope = "plain"
    if scope == "plain":
        nodes = min(nodes, 6)
        payload = create(root / scope, scope, models, nodes)
    p = payload[0]
    check(p["models"] == fingerprints and p["batch"] != source_batch, "new plan")
    files.write_once(
        root / "READY.json",
        dict(
            scope=scope,
            batch=p["batch"],
            source_batch=source_batch,
            nodes=nodes,
            plan_digest=files.digest(p),
        ),
    )
    print("CHAIN_READY", scope, nodes, p["batch"], flush=True)


def perform(root, cmd, index=None):
    ready = files.read(root / "READY.json")
    scope = ready["scope"]
    methods = suite(scope)
    base = root / scope
    check(not base.is_symlink(), "scope link")
    payload = run.reopen(base, suite=methods)
    p, v, rows, jobs = payload
    check(
        p["scope"] == scope
        and p["batch"] == ready["batch"]
        and ready["plan_digest"] == files.digest(p)
        and p["nodes"] == ready["nodes"],
        "dispatch drift",
    )
    if cmd == "status":
        print("CHAIN_STATUS", scope, p["nodes"], flush=True)
        run.status(base, p, jobs)
        return
    if cmd == "node":
        check(index is not None and 0 <= index < p["nodes"], "group index")
        with (
            run.fleet.locked(base / "run.lock", False),
            run.fleet.locked(base / f"node-{index:02}.lock", True),
        ):
            check(not (base / "PAUSE").exists() and not os.listdir(base / "halt"), "halted")
            if run.queue.available(base, jobs):
                once = base / f"started-{index:02}"
                once.touch(mode=0o600, exist_ok=False)
                try:
                    execute_group(base, index, payload)
                except Exception:
                    (base / "PAUSE").touch(mode=0o600)
                    raise
            else:
                print("NO_UNCLAIMED_WORK", flush=True)
        run.try_collect(base, p, rows, jobs, suite=methods)
        return
    check(cmd == "finish", "finish")
    with run.fleet.locked(base / "run.lock", True):
        run.collect(base, p, rows, jobs, suite=methods)
        final = files.read(base / "SEALED.json")
        check(
            final["meta"]["status"] == "complete" and final["meta"]["structure"] == p["structure"],
            "incomplete",
        )


def diagnose(a):
    if os.environ.get("PRIOR_PROBE"):
        notes = prior(Path(os.environ["PRIOR_PROBE"]), a.plan["batch"])
        print("CHAIN_PRIOR", a.plan["batch"], "previous diagnostic only", flush=True)
        return notes
    notes = []
    print("PROBE_BEGIN", a.plan["batch"], flush=True)
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as log, run.pp.quiet():

        def emit(record):
            print("PROBE", json.dumps(record, separators=(",", ":"), allow_nan=False), file=log, flush=True)
            notes.append(record)

        emit(probe.diagnose(a, emit))
    print("PROBE_END", a.plan["batch"], flush=True)
    return notes


def begin(dest):
    old = Path(os.environ["SOURCE_OUT"])
    nodes = int(os.environ.get("NODES", "10"))
    check(1 <= nodes <= 10, "number of allocations")
    with source.open_source(old) as a:
        p = a.plan
        models = Path(os.environ.get("MODELS") or p["model_root"])
        check(models.is_absolute() and models.is_dir(), "local weights")
        check_target(dest, old, models)
        devices(a.v)
        check(run.versions() == p["versions"], "environment drift")
        dest.mkdir(mode=0o700, parents=True, exist_ok=False)
        print(source.report(a), flush=True)
        notes = diagnose(a)
        scope = decision(notes, a.failures)
        files.write_once(
            dest / "decision.json",
            dict(
                batch=p["batch"],
                scope=scope,
                diagnostic=files.digest(notes),
                prior=bool(os.environ.get("PRIOR_PROBE")),
            ),
        )
        print(
            "CHAIN_DECISION",
            scope,
            "replayed",
            notes[-1]["attempted"],
            "witnesses",
            notes[-1]["witnesses"],
            flush=True,
        )
    dispatch(dest, scope, models.resolve(), nodes, p["batch"], p["models"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("begin", "node", "status", "finish"))
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    try:
        check((args.mode == "node") == (args.index is not None), "extra argument")
        root = Path(os.environ["CHAIN_OUT"])
        check(root.is_absolute() and not root.is_symlink(), "absolute chain directory")
        if args.mode == "begin":
            begin(root)
        else:
            perform(root, args.mode, args.index)
    except Exception as exc:
        print("CHAIN_INCOMPLETE", args.mode, run.diagnostic(exc), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
