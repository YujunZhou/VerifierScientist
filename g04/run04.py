"""G04 frozen-only controller. One process per eight-card node."""

import argparse
import hashlib
import json
import os
import secrets
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

import fleet
import prefix_probe as pp
import queue_g02 as files
import results as ledger
import runner as g03
import sources_g02 as src
import validation
from sources_g02 import check

import ab
import guided
import judge04
import queue04 as queue
import report04

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
FORMAT = "G04.1"


def inventory():
    manifest = HERE / "SHA256SUMS"
    entries = set()
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        p = HERE / name
        check(
            name == p.name and not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest() == digest,
            "G04 manifest",
        )
        entries.add(name)
    check({p.name for p in HERE.glob("*.py")} | {"g04.sh"} <= entries, "unlisted code")
    old, v, rows = g03.inventory()
    judge04.self_check()
    jobs = queue.grid(rows)
    structure = queue.summary(jobs)
    check(
        structure["modules"] == dict(A4=112, A9=80, B4=112, C4=32, C9=32)
        and structure["terminal_slots"] == 1216,
        "G04 inventory",
    )
    return (
        dict(
            format=FORMAT,
            head=old["head"],
            g02_pack=old["g02_pack"],
            g03_pack=old["pack"],
            seed=old["seed"],
            source_sha256=old["source_sha256"],
            pack=hashlib.sha256(manifest.read_bytes()).hexdigest(),
            structure=structure,
        ),
        v,
        rows,
        jobs,
    )


def versions():
    check(version("xgrammar") == "0.2.0", "use xgrammar 0.2.0 for sglang 0.5.12")
    guided.sampler04.sampler()
    return dict(src.versions(), xgrammar=version("xgrammar"), sampler=guided.sampler04.PIN)


def initialize(root, plan):
    g03.initialize(root, plan)
    (root / "halt").mkdir(mode=0o700)


def prepare(args, *, suite=None):
    keys, v, rows, jobs = inventory() if suite is None else suite.inventory(args.scope)
    src.project(v, REPO, rows)
    print(json.dumps(keys, ensure_ascii=False, indent=2))
    if args.mode == "plan":
        return
    models = args.models.resolve(strict=True)
    root = args.out.resolve()
    check(
        args.out.is_absolute()
        and not args.out.is_symlink()
        and not root.exists()
        and not root.is_relative_to(REPO)
        and not root.is_relative_to(models)
        and not any((p / "batch.json").exists() for p in root.parents),
        "new, external, non-nested OUT required",
    )
    check(1 <= args.nodes <= 12, "nodes")
    plan = dict(
        keys,
        batch=secrets.token_hex(12),
        join_key=secrets.token_hex(32),
        nodes=args.nodes,
        versions=versions(),
        repo=str(REPO),
        model_root=str(models),
        models=guided.dm.verify(v, models),
        created=time.time(),
    )
    initialize(root, plan)
    print("PREPARED", plan["format"], plan["batch"], plan["nodes"], "x 8")


def reopen(root, *, suite=None):
    p = files.read(root / "batch.json")
    check(
        p["format"] == (FORMAT if suite is None else suite.FORMAT)
        and p["repo"] == str(REPO)
        and (root / "run.lock").is_file(),
        "not this output or scope",
    )
    keys, v, rows, jobs = inventory() if suite is None else suite.inventory(p["scope"])
    check(all(p[k] == val for k, val in keys.items()), "G04 version or design changed")
    v.join_key = bytes.fromhex(p["join_key"])
    return p, v, rows, jobs


def check_block(b, plan, rows, name, job):
    side, alias, i = job
    check(
        set(b) == {"name", "batch", "owner", "usage", "cost", "seconds", "data"}
        and b["name"] == name
        and b["batch"] == plan["batch"]
        and validation.number(b["seconds"])
        and set(b["cost"]) == {"4", "9"},
        "block identity",
    )
    for u in b["cost"].values():
        validation.usage(u)
    check(b["usage"] == pp.totals(b["cost"].values()), "token accounting")
    if side[0] == "C":
        check(judge04.validate(alias, b["data"]) == b["usage"], "C call count mismatch")
        check(b["cost"]["9" if side[1] == "4" else "4"] == pp.usage(), "C model routing")
    else:
        row = rows[alias]
        arms = b["data"]
        usage = ab.validate(arms, row, i, *side)
        if row.split == "P":
            for m in arms.values():
                check(not m["effect"] or "item" in m["effect"], "missing item check")
        check(usage == b["usage"], "logical vs physical calls")
        for size in "49":
            expected = pp.totals(
                [
                    m[k]
                    for m in arms.values()
                    for k, model in [("router_usage", side[1]), ("worker_usage", "4")]
                    if size == model
                ]
            )
            check(expected == b["cost"][size], "wrong model routing")


def execute(v, meters, rows, job):
    side, alias, i = job
    if side[0] == "C":
        return judge04.run(meters[side[1]], alias)
    return ab.run(v, meters, rows[alias], i, *side)


def diagnostic(exc):
    # Exclude server responses, private paths and task text.
    stack = traceback.extract_tb(exc.__traceback__)
    return (
        type(exc).__name__ + "@" + ",".join(Path(t.filename).name + "+" + str(t.lineno) for t in stack[-4:])
    )


def work(root, plan, v, rows, jobs, engines, r, *, handlers=None):
    execute_one, validate_one = handlers or (execute, check_block)
    lock = threading.Lock()

    def lane():
        while True:
            name = queue.claim(root, jobs, r["owner"])
            if name is None:
                return
            meters = {k: guided.Meter(e) for k, e in engines.items()}
            tick = time.monotonic()
            try:
                data = execute_one(v, meters, rows, jobs[name])
                cost = {k: m.counts for k, m in meters.items()}
                block = dict(
                    name=name,
                    batch=plan["batch"],
                    owner=r["owner"],
                    usage=pp.totals(cost.values()),
                    cost=cost,
                    seconds=time.monotonic() - tick,
                    data=data,
                )
                validate_one(block, plan, rows, name, jobs[name])
                files.write_once(root / "blocks" / (name + ".json"), block)
                with lock:
                    r["completed"].append(name)
            except Exception as exc:
                # Stop new claims for this module but keep other treatments independent.
                err = dict(owner=r["owner"], job=name, error=diagnostic(exc))
                files.write_once(root / "claims" / name / "failure.json", err)
                try:
                    files.write_once(root / "halt" / name[:2], err)
                except FileExistsError:
                    pass
                with lock:
                    r["errors"].append(err)
            finally:
                with lock:
                    r["usage"] = pp.totals([r["usage"], *(m.counts for m in meters.values())])

    with ThreadPoolExecutor(max_workers=8) as pool:
        tasks = [pool.submit(lane) for _ in range(8)]
        for t in tasks:
            t.result()


def run_node(root, index, ids, plan, v, rows, jobs, *, handlers=None):
    start = time.monotonic()
    owner = f"{index:02}-" + secrets.token_hex(6)
    r = dict(
        owner=owner,
        batch=plan["batch"],
        start=time.time(),
        node=index,
        stage="sources",
        usage=pp.usage(),
        warmup_usage=pp.usage(),
        completed=[],
        errors=[],
        checks={},
        grammar={},
        verified=False,
        success=False,
    )
    files.write_once(
        root / "attempts" / (owner + ".json"), dict(owner=owner, batch=plan["batch"], start=r["start"])
    )
    try:
        with pp.quiet(), tempfile.TemporaryDirectory(prefix="g04-") as tmp:
            src.project(v, REPO, rows, Path(tmp).resolve())
            r["stage"] = "models"
            with guided.engines(v, Path(plan["model_root"]), ids, plan["models"]) as engines:
                r["models"] = {k: e.digest() for k, e in engines.items()}
                for size, devices in [("4", 6), ("9", 2)]:
                    r["stage"] = "warmup-" + size
                    notes = {}
                    try:
                        with ThreadPoolExecutor(max_workers=devices) as pool:
                            pp.warmup(pool, engines[size], notes)
                    finally:
                        r["warmup_usage"] = pp.totals([r["warmup_usage"], *notes.get("warmup", [])])
                    r["checks"][size] = notes["warmup_checks"]
                    r["stage"] = "grammar-" + size
                    probe = guided.canary(engines[size], devices)
                    r["grammar"][size] = probe["requests"]
                    r["warmup_usage"] = pp.totals([r["warmup_usage"], probe])
                r["stage"] = "work"
                try:
                    work(root, plan, v, rows, jobs, engines, r, handlers=handlers)
                finally:
                    check(r["models"] == {k: e.digest() for k, e in engines.items()}, "weight changed")
                    r["verified"] = True
                r["stage"] = "shutdown"
        r.update(success=not r["errors"], stage="module_error" if r["errors"] else "closed")
    except BaseException as exc:
        r["error"] = diagnostic(exc)
    finally:
        r["seconds"] = time.monotonic() - start
        r["gpu_hours"] = 8 * r["seconds"] / 3600
        files.write_once(root / "receipts" / (owner + ".json"), r)
    print(
        "GROUP",
        index,
        owner,
        r["stage"],
        len(r["completed"]),
        r.get("error", ""),
        r["errors"][:3],
        flush=True,
    )
    return r["success"]


def collect(root, plan, rows, jobs, *, suite=None):
    validator, renderer = (
        (check_block, report04.render) if suite is None else (suite.check_block, suite.render)
    )
    target = root / "SEALED.json"
    if target.exists():
        final = files.read(target)
        check(final["meta"]["batch"] == plan["batch"], "foreign report")
        print(final["report"], flush=True)
        return
    check(not (root / "PAUSE").exists() and not os.listdir(root / "halt"), "paused or failed, check status")
    check(
        set(os.listdir(root / "claims")) == set(jobs) == {p.stem for p in (root / "blocks").glob("*.json")},
        "partial run",
    )
    blocks = {}
    for name, job in jobs.items():
        b = files.read(root / "blocks" / (name + ".json"))
        validator(b, plan, rows, name, job)
        blocks[name] = b
    receipt = ledger.reconcile(root, plan, blocks)
    for f in (root / "receipts").glob("*.json"):
        r = files.read(f)
        if r["verified"]:
            check(r["grammar"] == {"4": 6, "9": 2}, "missing grammar checks")
    costs = {}
    for side in plan["structure"]["modules"]:
        costs[side] = pp.totals([b["usage"] for name, b in blocks.items() if name.startswith(side)])
    meta = dict(
        **receipt,
        format=plan["format"],
        head=plan["head"],
        batch=plan["batch"],
        seed=plan["seed"],
        structure=plan["structure"],
        nodes=plan["nodes"],
        costs=costs,
        models={k: m["revision"] for k, m in plan["models"].items()},
    )
    text = renderer(meta, rows, jobs, {n: b["data"] for n, b in blocks.items()})
    files.write_once(target, dict(meta=meta, report=text))
    print(text, flush=True)


def try_collect(root, plan, rows, jobs, *, suite=None):
    # Print on the last node before its execution identity is released.
    if (
        (root / "PAUSE").exists()
        or os.listdir(root / "halt")
        or len(list((root / "blocks").glob("*.json"))) != len(jobs)
    ):
        return
    try:
        with fleet.locked(root / "run.lock", True):
            if not (root / "SEALED.json").exists():
                collect(root, plan, rows, jobs, suite=suite)
    except ValueError as exc:
        if str(exc) != "another active allocation or management command":
            raise


def status(root, plan, jobs):
    receipts = [files.read(p) for p in (root / "receipts").glob("*.json")]
    print(
        json.dumps(
            dict(
                batch=plan["batch"],
                sealed=(root / "SEALED.json").exists(),
                paused=(root / "PAUSE").exists(),
                claimed=len(os.listdir(root / "claims")),
                completed=len(list((root / "blocks").glob("*.json"))),
                expected=len(jobs),
                attempts_without_receipt=len(list((root / "attempts").glob("*.json"))) - len(receipts),
                halted=[files.read(p) for p in (root / "halt").iterdir() if not p.name.startswith(".")],
                failed=[(r["node"], r["stage"], r.get("error")) for r in receipts if not r["success"]],
                recorded_process_gpu_hours=sum(r["gpu_hours"] for r in receipts),
            ),
            indent=2,
        )
    )


def main(suite=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "prepare", "status", "node", "collect", "recover"])
    parser.add_argument("--models", type=Path)
    parser.add_argument("--nodes", type=int)
    parser.add_argument("--index", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--all-stopped", action="store_true")
    if suite is not None:
        parser.add_argument("--scope", choices=("all", "extra"), default="all")
    args = parser.parse_args()
    if args.mode in ("plan", "prepare"):
        return prepare(args, suite=suite)
    root = args.out.resolve(strict=True)
    plan, v, rows, jobs = reopen(root, suite=suite)
    if args.mode == "status":
        return status(root, plan, jobs)
    if args.mode == "node":
        index = args.index
        check(0 <= index < plan["nodes"], "node index")
        success = True
        with fleet.locked(root / "run.lock", False), fleet.locked(root / f"node-{index:02}.lock", True):
            if queue.available(root, jobs):
                check(plan["versions"] == versions(), "version mismatch")
                ids = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")]
                check(len(set(ids)) == len(ids) == 8, "eight distinct devices")
                v.servers._devices({"base": ids})
                handlers = None if suite is None else (suite.execute, suite.check_block)
                success = run_node(root, index, ids, plan, v, rows, jobs, handlers=handlers)
            else:
                print("NO_UNCLAIMED_WORK")
        try_collect(root, plan, rows, jobs, suite=suite)
        if not success:
            raise SystemExit(1)
        return
    with fleet.locked(root / "run.lock", True):
        if args.mode == "recover":
            check(args.all_stopped, "confirm all groups stopped")
            print(queue.recover(root, jobs, plan))
        else:
            collect(root, plan, rows, jobs, suite=suite)


if __name__ == "__main__":
    main()
