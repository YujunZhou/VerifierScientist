"""Dedicated G05.2 overnight entry point. Reuse the audited G04.4 stage controller in this process."""

import os
import sys
import tempfile
from types import SimpleNamespace

import acquire44
import fork05
import time
import re
from contextlib import contextmanager
from pathlib import Path

import dispatch44 as controller
import policy_n
import report_n
import study_n


@contextmanager
def installed():
    previous = controller.suite, controller.policy44, controller.report44
    controller.suite, controller.policy44, controller.report44 = study_n, policy_n, report_n
    try:
        yield
    finally:
        controller.suite, controller.policy44, controller.report44 = previous


def sandbox_probe(v, rows):
    """One deterministic, synthetic stop and a zero-generation replay in each real sandbox."""
    run = controller.run

    def stop(*args, **kwargs):
        return dict(text='{"final":"probe"}', finish_reason="eos", prompt_ids=[1], generated_ids=[2])

    with tempfile.TemporaryDirectory(prefix="g052-check-") as folder:
        run.src.project(v, run.REPO, rows, Path(folder).resolve())
        for row in rows.values():
            meters = {size: acquire44.Synthetic(SimpleNamespace(generate=stop)) for size in "49"}
            original = fork05.run(v, meters, row, "9", 11, train_r_panel=True)
            copy = fork05.run(
                v, meters, row, "9", 12, train_r_panel=True, prefix=original, at=0, action=original.steps[0]
            )
            if len(original.calls) != 1 or copy.calls or not fork05.same(original, copy):
                raise ValueError("sandbox probe")


def preflight():
    """Check offline inputs without opening a queue or starting inference."""
    run = controller.run
    root = Path(os.environ["MODELS"])
    if not root.is_absolute() or not root.is_dir():
        raise ValueError("absolute local models directory required")
    with run.pp.quiet():
        _, v, rows, _ = study_n.inventory("screen")
        sandbox_probe(v, rows)
        run.versions()
        run.guided.dm.verify(v, root.resolve(strict=True))
    print("G052_PREFLIGHT_OK")


def launch_args(root, values, nodes, *, window=1200):
    if len(values) != 1 or values[0] not in {str(i) for i in range(nodes)}:
        raise ValueError("invalid slot")
    if values[0] == "0":
        if root.exists() or root.is_symlink():
            raise ValueError("no second launch")
        return ["first"]
    cutoff = time.monotonic() + window
    while not (root / "SESSION.json").is_file():
        if time.monotonic() >= cutoff:
            raise TimeoutError("leader not ready")
        time.sleep(2)
    if root.is_symlink() or controller.initial(root)["nodes"] != nodes:
        raise ValueError("wrong batch")
    return ["node", values[0]]


def main():
    if sys.argv[1:] == ["preflight"]:
        try:
            preflight()
        except Exception as exc:
            print("G052_PREFLIGHT_FAILED", controller.run.diagnostic(exc), file=sys.stderr)
            return 1
        return 0
    if len(sys.argv) < 2 or sys.argv[1] not in {"plan", "launch", "status", "finish"}:
        sys.exit("Use night/run.sh")
    if sys.argv[1] != "plan":
        token = os.environ.get("G052_ID", "")
        root = Path(os.environ.get("G052_OUT", ""))
        if (
            not re.fullmatch("[0-9a-f]{24}", token)
            or not root.is_absolute()
            or root.name != "g052-" + token
            or root.is_symlink()
        ):
            sys.exit("Use a fresh absolute G052_OUT ending in /g052-$G052_ID")
        os.environ.update(WAVE_OUT=str(root), WAVE_ID=token)
        if sys.argv[1] == "launch":
            count = os.environ.setdefault("NODES", "8")
            if count not in {str(i) for i in range(1, 9)}:
                sys.exit("NODES must be 1..8")
            try:
                sys.argv[1:] = launch_args(root, sys.argv[2:], int(count))
            except Exception as exc:
                print("G052_LAUNCH_FAILED", controller.run.diagnostic(exc), file=sys.stderr)
                return 1
    with installed():
        return controller.main()


if __name__ == "__main__":
    sys.exit(main())
