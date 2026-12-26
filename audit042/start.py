"""Standalone, read-only replay. No original queue management commands."""

import argparse
import json
import os
from pathlib import Path
import sys

import audit_source as audit
import probe
import run04 as run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("inspect", "probe"))
    args = parser.parse_args()
    source = Path(os.environ["SOURCE_OUT"])
    stage = "inventory"
    try:
        with audit.open_source(source) as a:
            print(audit.report(a), flush=True)
            if args.command == "inspect":
                return
            stage = "diagnostic"
            print("PROBE_BEGIN", a.plan["batch"], flush=True)
            with os.fdopen(os.dup(1), "w", encoding="utf-8") as log, run.pp.quiet():

                def emit(obj):
                    print(
                        "PROBE",
                        json.dumps(obj, ensure_ascii=True, separators=(",", ":"), allow_nan=False),
                        file=log,
                        flush=True,
                    )

                emit(probe.diagnose(a, emit))
            print("PROBE_END", a.plan["batch"], flush=True)
    except Exception as exc:
        print("AUDIT_INCOMPLETE", stage, run.diagnostic(exc), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
