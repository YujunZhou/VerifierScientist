"""Tie the veRL driver lifetime to the node process on Linux, before importing torch."""

import ctypes
import os
import signal
import sys


def guarded(argv):
    return [argv[0], os.path.abspath(__file__), str(os.getpid()), *argv[1:]]


def main(owner, args):
    if args[:2] != ["-m", "verl.trainer.main_ppo"]:
        raise ValueError("expected the pinned veRL driver")
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != owner:
        raise SystemExit("veRL driver lost its owner")
    os.execv(sys.executable, [sys.executable, *args])


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:])
