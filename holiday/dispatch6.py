"""Isolate four GPU queues. No API, cluster submission, edits to old outputs, or training."""

import builtins
import hashlib
import os
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import dispatch44 as w
import dispatch_n
from sources_g02 import check

import schedule6 as sched
from sources6 import project_subset
from study6 import Study

run = w.run
files = w.files
basic_diagnostic = run.diagnostic


def safe_error(exc):
    record = basic_diagnostic(exc)
    # The service error contains its private port. Keep only the numeric exit status.
    if type(exc) is RuntimeError and len(exc.args) == 1 and type(exc.args[0]) is str:
        m = re.fullmatch(r"SGLang 端口 [0-9]{1,5} 提前退出，退出码 (-?[0-9]{1,3})", exc.args[0])
        if m and -255 <= int(m[1]) <= 255:
            return record + "/backend_exit=" + str(int(m[1]))
    return record


def join(base, slot, count, failed):
    if slot:
        deadline = time.monotonic() + 2100
        while not (base / "SESSION.json").is_file():
            check(not failed.exists(), "leader preflight stopped")
            if time.monotonic() >= deadline:
                raise TimeoutError("leader not ready")
            time.sleep(2)
    return dispatch_n.launch_args(base, [str(slot)], count, window=0)


@contextmanager
def installed(study):
    original_print = getattr(w, "print", None)

    def compact(*args, **kwargs):
        if len(args) == 1 and isinstance(args[0], str) and args[0].startswith("G06_BEGIN "):
            args = (args[0].split("\nDETAIL_KEY ", 1)[0],)
        (original_print or builtins.print)(*args, **kwargs)

    old_error = run.diagnostic
    run.diagnostic = safe_error
    w.print = compact
    project = run.src.project
    run.src.project = project_subset
    old = w.suite, w.policy44, w.report44
    w.suite = w.policy44 = w.report44 = study
    try:
        yield
    finally:
        w.suite, w.policy44, w.report44 = old
        run.src.project = project
        run.diagnostic = old_error
        if original_print is None:
            del w.print
        else:
            w.print = original_print


def fleet():
    nodes = int(os.environ.get("G06_NODES", "25"))
    hours = int(os.environ.get("G06_HOURS", "10"))
    layout = sched.layout(nodes)
    check(4 <= hours <= 24, "target hours")
    return layout, hours


def configuration():
    layout, hours = fleet()
    token = os.environ["G06_ID"]
    root = Path(os.environ["G06_OUT"])
    models = Path(os.environ["MODELS"])
    check(
        re.fullmatch(r"[a-f0-9]{24}", token)
        and root.is_absolute()
        and root.name == "g06-" + token
        and not root.is_symlink()
        and root.parent.is_dir()
        and models.is_absolute()
        and models.is_dir(),
        "invalid paths or id",
    )
    for folder in (run.REPO, models):
        check(not root.resolve().is_relative_to(folder.resolve()), "nested output")
    check(
        not any(
            (p / name).exists()
            for p in root.resolve().parents
            for name in ("SESSION.json", "FLEET.json", "batch.json", "READY.json")
        ),
        "nested",
    )
    manifest = dict(
        version="G06",
        revision=run.src.revision(run.REPO),
        code=str(run.REPO),
        pack=hashlib.sha256((Path(__file__).parent / "SHA256SUMS").read_bytes()).hexdigest(),
        nodes=len(layout),
        hours=hours,
        models=str(models.resolve()),
        id=token,
    )
    return root, models, layout, manifest


def studies(layout, hours):
    return [Study(name, sum(1 for t, _, _ in layout if t == name), hours) for name in sched.ORDER]


def init():
    root, models, layout, m = configuration()
    check(not root.exists(), "no second init")
    with run.pp.quiet():
        for study in studies(layout, m["hours"]):
            _, v, rows, _ = study.inventory("screen")
            if study.track == "native":
                dispatch_n.sandbox_probe(v, rows)
                run.versions()
                run.guided.dm.verify(v, models.resolve(strict=True))
    root.mkdir(mode=0o700, exist_ok=False)
    files.write_once(root / "FLEET.json", m)
    print("G06_READY", len(layout), m["hours"], flush=True)


def launch(root, models, layout, hours, slot):
    check(slot in {str(i) for i in range(len(layout))}, "unique node index required")
    t, i, count = layout[int(slot)]
    base = root / t
    print("G06_NODE", t, i, "of", count, flush=True)
    with (
        installed(Study(t, count, hours)),
        run.fleet.locked(root / f"host-{w.host()}.lock", True),
    ):
        failed = root / (t + ".START_FAILED")
        check(not failed.exists(), "leader failure")
        args = join(base, i, count, failed)
        if args == ["first"]:
            try:
                w.begin(base, models, count)
            except Exception:
                failed.touch(mode=0o600, exist_ok=True)
                raise
        w.node(base, i)


def closed(root, study, detail=False):
    """Print even sealed earlier phases of an incomplete queue. Never merge phases."""
    with installed(study):
        base = root / study.track
        phase, why, _ = w.active(base)
        complete = phase == "done"
        if complete:
            w.finish(base, echo=False)
        for key in w.history_for(base, phase):
            stamp = files.read(base / f"{key}.decision")
            if not complete:
                # For an interrupted later phase, re-verify the sealed prefix from scratch.
                p = files.read(base / key / "batch.json")
                check(
                    stamp["parent"] == files.digest(p) and stamp["snapshot"] == w.digest_stage(base / key),
                    "partial seal",
                )
                _, _, rows, jobs = w.payload(base, key, p)
                meta, data = w.sealed(base / key, p, rows, jobs)
                records = study.flatten(jobs, data)
                ev = study.phase_evidence(base / key, p, meta, records)
                check(
                    ev == stamp["evidence"]
                    and study.make(key, p, meta, records, jobs, data, ev, *stamp["next"]) == stamp["report"],
                    "partial summary",
                )
            for line in stamp["report"].splitlines():
                if detail or not line.startswith("DETAIL"):
                    print(line)
        print("G06_CLOSED" if complete else "G06_PARTIAL", study.track, phase, why)
        return complete


def main(args):
    cmd, *rest = args
    if cmd == "plan" and not rest:
        for study in studies(*fleet()):
            p, _, _, _ = study.inventory("screen")
            print("PLAN", study.track, study.nodes, p["structure"]["blocks"], "screen")
        return 0
    if cmd == "init" and not rest:
        init()
        return 0
    root, models, layout, m = configuration()
    check(files.read(root / "FLEET.json") == m, "wrong group/version")
    os.environ.update(WAVE_ID=m["id"])
    if cmd == "launch" and len(rest) == 1:
        launch(root, models, layout, m["hours"], rest[0])
        return 0
    check(cmd in ("status", "finish", "detail") and not rest, "unknown command")
    ok = True
    for study in studies(layout, m["hours"]):
        try:
            if cmd == "status":
                with installed(study):
                    print("G06_STATUS", study.track, flush=True)
                    base = root / study.track
                    w.preview(base)
                    phase, _, _ = w.active(base)
                    if phase != "done":
                        folder = base / phase
                        failed = any(
                            not files.read(q)["success"] for q in (folder / "receipts").glob("*.json")
                        )
                        if failed or (folder / "PAUSE").exists() or any((folder / "halt").iterdir()):
                            ok = False
            else:
                ok = closed(root, study, cmd == "detail") and ok
        except Exception as exc:
            ok = False
            print("G06_UNAVAILABLE", study.track, run.diagnostic(exc), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception as exc:
        print("G06_INCOMPLETE", run.diagnostic(exc), file=sys.stderr, flush=True)
        sys.exit(1)
