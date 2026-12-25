"""G03. One process and eight local TP1 services per host, no remote API or training."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import secrets
import tempfile
import threading
import time

import fleet as g02
import prefix_probe as pp
import queue_g02 as files
import sources_g02 as src
from sources_g02 import check

import dual_models
import results
import schedule as sched
from role_pair import run_pair

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def check_pack():
    manifest = HERE / "SHA256SUMS"
    entries = set()
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        f = HERE / name
        check(
            f.name == name
            and not f.is_symlink()
            and hashlib.sha256(f.read_bytes()).hexdigest() == expected,
            "G03 manifest",
        )
        entries.add(name)
    check({f.name for f in HERE.glob("*.py")} | {"qwen9.lock", "g03.sh"} <= entries, "unlisted code")
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def inventory():
    v = src.load_repo(REPO)
    rows = src.plan(v)
    check(
        len({r.family for r in rows.values() if r.split == "P"}) == 8,
        "expected eight distinct P families",
    )
    keys = dict(
        format=results.FORMAT,
        head=src.revision(REPO),
        base_head=src.BASE_HEAD,
        g02_pack=g02.check_pack(),
        pack=check_pack(),
        source_sha256=src.SHA,
        structure=sched.describe(rows),
        seed=pp.SEED,
    )
    check(
        keys["structure"]
        == dict(
            tasks=40,
            families=20,
            base_roots=80,
            base_prefixes=320,
            base_slots=640,
            extra_prefixes=192,
            max_slots=1024,
            devices_per_model=4,
        ),
        "unexpected design",
    )
    return keys, v, rows


def initialize(root, plan):
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name in ("claims", "blocks", "attempts", "receipts", "retired"):
        (root / name).mkdir(mode=0o700)
    (root / "run.lock").touch(mode=0o600)
    files.write_once(root / "batch.json", plan)


def prepare(args):
    keys, v, rows = inventory()
    src.project(v, REPO, rows)
    print(json.dumps(keys, indent=2), flush=True)
    if args.mode == "plan":
        return
    check(1 <= args.nodes <= 12, "1 to 12 nodes")
    models = args.models.resolve(strict=True)
    root = args.out.resolve()
    check(
        not root.exists()
        and not args.out.is_symlink()
        and not root.is_relative_to(REPO)
        and not root.is_relative_to(models),
        "new external output",
    )
    check(not any((p / "batch.json").exists() for p in root.parents), "do not nest batches")
    plan = dict(
        keys,
        batch=secrets.token_hex(12),
        nodes=args.nodes,
        versions=src.versions(),
        repo=str(REPO),
        model_root=str(models),
        models=dual_models.verify(v, models),
        created=time.time(),
    )
    initialize(root, plan)
    print("PREPARED", results.FORMAT, plan["batch"], args.nodes, "x 8", flush=True)


def read_plan(root):
    plan = files.read(root / "batch.json")
    check(plan["format"] == results.FORMAT and plan["repo"] == str(REPO), "use the original G03 checkout")
    keys, v, rows = inventory()
    check(all(plan[k] == value for k, value in keys.items()), "batch version or design changed")
    check(plan["versions"] == src.versions(), "environment mismatch")
    return plan, v, rows


def work(root, plan, v, rows, engines, record):
    # Each lane claims one unique prefix and replays it locally. The last P
    # completion may unlock all additional jobs, even after other hosts exit.
    state = threading.Condition()
    stop = threading.Event()
    active = 0

    def lane():
        nonlocal active
        while True:
            with state:
                while True:
                    if stop.is_set() or (root / "PAUSE").exists():
                        return
                    job = sched.claim(root, rows, record["owner"])
                    if job is not None:
                        active += 1
                        break
                    if not active:
                        return
                    state.wait()
            meters = {k: g02.Meter(e) for k, e in engines.items()}
            name = sched.tag(job)
            now = time.monotonic()
            try:
                row = rows[job[0]]
                pair = run_pair(v, meters, row, *job[1:])
                total = pp.totals([m.counts for m in meters.values()])
                block = dict(
                    pair,
                    task=row.alias,
                    family=row.family,
                    domain=row.domain,
                    split=row.split,
                    i=job[1],
                    prompt=job[2],
                    router=job[3],
                    batch=plan["batch"],
                    owner=record["owner"],
                    usage=total,
                    seconds=time.monotonic() - now,
                )
                results.validate(block, row, job, plan["batch"])
                files.write_once(sched.path(root, job), block)
                with state:
                    record["completed"].append(name)
            except BaseException as ex:
                stop.set()
                files.write_once(
                    root / "claims" / name / "failure.json",
                    dict(error=type(ex).__name__, owner=record["owner"]),
                )
                raise
            finally:
                with state:
                    record["usage"] = pp.totals([record["usage"], *(m.counts for m in meters.values())])
                    active -= 1
                    state.notify_all()

    with ThreadPoolExecutor(max_workers=8) as pool:
        tasks = [pool.submit(lane) for _ in range(8)]
        try:
            for f in as_completed(tasks):
                f.result()
        finally:
            with state:
                stop.set()
                state.notify_all()


def run_node(root, index, ids, plan, v, rows):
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
        checks={},
        verified=False,
        success=False,
    )
    files.write_once(
        root / "attempts" / (owner + ".json"), dict(owner=owner, batch=plan["batch"], start=r["start"])
    )
    try:
        with pp.quiet(), tempfile.TemporaryDirectory(prefix="g03-") as tmp:
            src.project(v, REPO, rows, Path(tmp).resolve())
            r["stage"] = "models"
            with dual_models.engines(v, Path(plan["model_root"]), ids, plan["models"]) as engines:
                r["models"] = {k: e.digest() for k, e in engines.items()}
                for size in sched.SIZES:
                    r["stage"] = "warmup-" + size
                    report = {}
                    try:
                        with ThreadPoolExecutor(max_workers=4) as pool:
                            pp.warmup(pool, engines[size], report)
                    finally:
                        r["warmup_usage"] = pp.totals([r["warmup_usage"], *report.get("warmup", [])])
                    r["checks"][size] = report["warmup_checks"]
                r["stage"] = "pairs"
                try:
                    work(root, plan, v, rows, engines, r)
                finally:
                    check(r["models"] == {k: e.digest() for k, e in engines.items()}, "model changed")
                    r["verified"] = True
                r["stage"] = "shutdown"
        r.update(success=True, stage="closed")
    except BaseException as exc:
        r["error"] = type(exc).__name__
    finally:
        r.update(seconds=time.monotonic() - start)
        r["gpu_hours"] = r["seconds"] * 8 / 3600
        files.write_once(root / "receipts" / (owner + ".json"), r)
    print(
        "GROUP",
        index,
        owner,
        "stage",
        r["stage"],
        "blocks",
        len(r["completed"]),
        "error",
        r.get("error", "none"),
    )
    if not r["success"]:
        raise SystemExit(1)


def node(root, index):
    check(0 <= index < 12, "node index")
    with g02.locked(root / "run.lock", False), g02.locked(root / f"node-{index:02}.lock", True):
        plan, v, rows = read_plan(root)
        check(index < plan["nodes"], "outside planned group count")
        if not sched.available(root, rows):
            print("PAUSED" if (root / "PAUSE").exists() else "NO_UNCLAIMED_WORK")
            return
        ids = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")]
        check(len(set(ids)) == len(ids) == 8, "expected eight exclusive GPUs")
        v.servers._devices({"base": ids})
        run_node(root, index, ids, plan, v, rows)


def status(root, plan):
    gate = root / "expansion.json"
    starts = list((root / "attempts").glob("*.json"))
    records = [files.read(p) for p in (root / "receipts").glob("*.json")]
    done = len(list((root / "blocks").glob("*.json")))
    print(
        json.dumps(
            dict(
                format=plan["format"],
                head=plan["head"],
                batch=plan["batch"],
                prepared_nodes=plan["nodes"],
                base_prefixes=plan["structure"]["base_prefixes"],
                expansion=files.read(gate) if gate.exists() else None,
                completed_prefixes=done,
                claims=len(os.listdir(root / "claims")),
                attempts_pending_or_lost=len(starts) - len(records),
                failed=sum(not r["success"] for r in records),
                recorded_process_gpu_hours=sum(r["gpu_hours"] for r in records),
                paused=(root / "PAUSE").exists(),
                sealed=(root / "return.zip").is_file(),
            ),
            indent=2,
        )
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("plan", "prepare", "node", "status", "collect", "recover"):
        p = sub.add_parser(mode)
        if mode != "plan":
            p.add_argument("--out", type=Path, required=True)
        if mode == "prepare":
            p.add_argument("--models", type=Path, required=True)
            p.add_argument("--nodes", type=int, required=True)
        if mode == "node":
            p.add_argument("--index", type=int, required=True)
        if mode == "recover":
            p.add_argument("--all-stopped", action="store_true", required=True)
    args = parser.parse_args()
    if args.mode in ("plan", "prepare"):
        return prepare(args)
    root = args.out.resolve(strict=True)
    # Reject foreign (including G02) batches before creating a lock file.
    plan = files.read(root / "batch.json")
    check(plan["format"] == results.FORMAT and (root / "run.lock").is_file(), "not a G03 batch")
    if args.mode == "status":
        return status(root, plan)
    if args.mode == "node":
        return node(root, args.index)
    with g02.locked(root / "run.lock", True):
        plan, _, rows = read_plan(root)
        if args.mode == "recover":
            print(json.dumps(sched.recover(root, rows, plan["batch"])))
        else:
            results.collect(root, plan, rows)


if __name__ == "__main__":
    main()
