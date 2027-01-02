"""Single automatic training hand-off. One eight-GPU allocation per independent run."""

from pathlib import Path
import json
import subprocess
import time
from g09.store import check, digest, locked, pack, publish
from . import queue, protocol as p
from .teach import ARMS

CELLS = tuple((str(k), a) for k in range(4) for a in ARMS)
HOME = Path(__file__).resolve().parents[1]


def folder(root):
    return root.with_name(root.name + "-rq4")


def validate(root, meta):
    check(queue.status(root)["state"] == "final", "inference incomplete")
    paths = (root / "teach.sha256").read_text().splitlines()
    check(len(paths) == 4, "incomplete exports")
    for fold, line in enumerate(paths):
        name = f"teach-{fold}.json"
        check(
            line == digest((root / name).read_bytes()) + "  " + name, "changed export"
        )
    out = folder(root)
    with locked(root / "sweep.lock", wait=True):
        check(not out.is_symlink(), "no linked output")
        if not out.exists():
            out.mkdir(mode=0o700)
            publish(out / "BATCH", pack(meta))
        check((out / "BATCH").read_bytes() == pack(meta), "different sweep")
    return out


def summary(root, out, meta):
    """Read at most sixteen tiny result tables. No trajectory or reward-log reread."""
    with locked(out / "table.lock", wait=True):
        cells = {}
        stamps = []
        for fold, arm in CELLS:
            cell = out / f"{fold}-{arm}"
            done = cell / "LATEST.txt"
            if not done.exists():
                continue
            lines = done.read_bytes().splitlines(keepends=True)
            check(
                lines[0].decode().strip()
                == f"G11_TEACH size={meta['size']} fold={fold} seed=11"
                and lines[1].decode().startswith("ARM " + arm + " ")
                and lines[-1].decode().strip()
                == "END_TEACH " + digest(b"".join(lines[:-1])),
                "training report",
            )
            stamp = json.loads((cell / "input.json").read_text())
            check(
                stamp["sha256"] == digest((root / f"teach-{fold}.json").read_bytes())
                and stamp["model"] == meta["fp"]
                and stamp["arm"] == arm
                and stamp["fold"] == int(fold),
                "training identity",
            )
            result = json.loads((cell / arm / "eval.json").read_text())
            table = result["table"]
            check(set(table) == set(p.SOURCES), "missing source")
            cells[fold, arm] = table
            stamps.append(f"{fold} " + lines[1].decode().strip())
        state = "final" if len(cells) == len(CELLS) else "partial"
        rows = [
            f"G11_TRAIN size={meta['size']} batch={meta['batch']} cells={len(cells)}/16 state={state}",
            "arm source folds families requests D R base trained minus_base gain loss change",
        ]
        for arm in ARMS:
            for src in p.SOURCES:
                group = [table[src] for (fold, a), table in cells.items() if a == arm]
                if not group:
                    continue
                n = sum(r["families"] for r in group)
                q = sum(r["requests"] for r in group)
                scores = [
                    sum(r[k] * r["families"] for r in group) / n
                    for k in "D R base trained minus_base gain loss change".split()
                ]
                rows.append(
                    f"{arm} {src} {len(group)} {n} {q} "
                    + " ".join(f"{x:.6f}" for x in scores)
                )
        data = ("\n".join(rows + stamps) + "\n").encode()
        publish(out / "TRAIN.txt", data + f"END_TRAIN {digest(data)}\n".encode())
        return len(cells)


def run(root, meta, node, invoke=subprocess.run):
    check(type(node) is int and 0 <= node < meta["n"], "training node")
    out = validate(root, meta)
    with locked(out / f"node-{node}.lock") as own:
        check(own, "duplicate training node")
        for fold, arm in CELLS:
            target = out / f"{fold}-{arm}"
            with locked(out / f"{fold}-{arm}.lock") as free:
                if not free or target.exists():
                    continue
                if (out / "FAULT").exists():
                    break
                print("G11_TRAIN_BEGIN", fold, arm, node, flush=True)
                try:
                    invoke(
                        [
                            "bash",
                            "g11/teach.sh",
                            str(root / f"teach-{fold}.json"),
                            str(target),
                            arm,
                        ],
                        cwd=HOME,
                        check=True,
                    )
                    check((target / "LATEST.txt").is_file(), "missing training output")
                    summary(root, out, meta)
                except Exception:
                    publish(out / "FAULT", f"{fold} {arm}\n".encode())
                    raise
        done = summary(root, out, meta)
        print("G11_TRAIN_RELEASE", node, done, "/16", flush=True)
        check(not (out / "FAULT").exists(), "training fault")


def resume(root, meta):
    """Archive incomplete cells only after operators remedied the external cause."""
    from contextlib import ExitStack

    out = validate(root, meta)
    with ExitStack() as stack:
        for i in range(meta["n"]):
            check(
                stack.enter_context(locked(out / f"node-{i}.lock")),
                "training still active",
            )
        done = summary(root, out, meta)
        pending = [out / f"{fold}-{arm}" for fold, arm in CELLS]
        failed = [f for f in pending if f.exists() and not (f / "LATEST.txt").exists()]
        if (out / "FAULT").exists():
            failed.append(out / "FAULT")
        check(all(not f.is_symlink() for f in failed), "linked output")
        if failed:
            keep = out / f"interrupted-{time.time_ns()}"
            keep.mkdir(mode=0o700)
            for f in failed:
                f.rename(keep / f.name)
        print("G11_TRAIN_RESUMED", done, "/16", flush=True)
