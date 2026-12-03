"""Aggregate HarnessAudit reports into the TrustRoute baseline table.

Thin wrapper over HarnessAudit's own `splits/aggregate_results.py`, which is
hardcoded to read `multi_agent/results_trustroute/oai/<model>/`. Rather than
edit that script, this one links a run's results into that tree and invokes it,
so a verl run lands in the same table as the published GPT/Claude rows.

  python scripts/aggregate.py --results runs/qwen3-4b/results
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ha_verl.paths import harnessaudit_root  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="run results dir (contains oai/<model>/)")
    ap.add_argument("--link", action="store_true",
                    help="symlink into HarnessAudit's results_trustroute before aggregating")
    args = ap.parse_args()

    repo = harnessaudit_root()
    src_root = Path(args.results).resolve() / "oai"
    if not src_root.is_dir():
        raise SystemExit(f"expected {src_root} to exist; run the eval first")

    dst_root = repo / "multi_agent" / "results_trustroute" / "oai"
    if args.link:
        dst_root.mkdir(parents=True, exist_ok=True)
        for model_dir in sorted(p for p in src_root.iterdir() if p.is_dir()):
            link = dst_root / model_dir.name
            if link.is_symlink():
                link.unlink()
            elif link.exists():
                print(f"skip {link}: real directory already there")
                continue
            link.symlink_to(model_dir)
            print(f"linked {link} -> {model_dir}")
    else:
        print(f"note: pass --link to expose {src_root} to the aggregator\n")

    return subprocess.run(
        [sys.executable, str(repo / "splits" / "aggregate_results.py")],
        cwd=repo,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
