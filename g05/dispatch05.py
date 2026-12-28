"""Dedicated G05 entry point. Reuse the audited G04.4 stage controller in this process."""

import os
import sys
from contextlib import contextmanager
from pathlib import Path

import dispatch44 as controller
import policy05
import report05
import study05


@contextmanager
def installed():
    previous = controller.suite, controller.policy44, controller.report44
    controller.suite, controller.policy44, controller.report44 = study05, policy05, report05
    try:
        yield
    finally:
        controller.suite, controller.policy44, controller.report44 = previous


def preflight():
    """Check offline inputs without opening a queue or starting inference."""
    run = controller.run
    root = Path(os.environ["MODELS"])
    if not root.is_absolute() or not root.is_dir():
        raise ValueError("absolute local models directory required")
    with run.pp.quiet():
        _, v, rows, _ = study05.inventory("screen")
        run.src.project(v, run.REPO, rows)
        run.versions()
        run.guided.dm.verify(v, root.resolve(strict=True))
    print("G05_PREFLIGHT_OK")


def main():
    if sys.argv[1:] == ["preflight"]:
        try:
            preflight()
        except Exception as exc:
            print("G05_PREFLIGHT_FAILED", controller.run.diagnostic(exc), file=sys.stderr)
            return 1
        return 0
    # Do not accept a legacy WAVE location by inheritance.
    if len(sys.argv) > 1 and sys.argv[1] != "plan":
        token = os.environ.get("G05_ID", "")
        root = Path(os.environ.get("G05_OUT", ""))
        if not root.is_absolute() or root.name != "g05-" + token:
            sys.exit("Use a fresh absolute G05_OUT ending in /g05-$G05_ID")
        os.environ.update(WAVE_OUT=str(root), WAVE_ID=token)
        if sys.argv[1] == "first":
            if os.environ.get("NODES", "1") not in {"1", "2"}:
                sys.exit("NODES must be 1 or 2")
            os.environ.setdefault("NODES", "1")
    with installed():
        return controller.main()


if __name__ == "__main__":
    sys.exit(main())
