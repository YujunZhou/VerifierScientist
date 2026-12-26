"""One queue for G04.2, or only its independent extension if G04.1 exists."""

from pathlib import Path
import hashlib
import sys
import run04
from sources_g02 import check

import study
from study import check_block as check_block, execute as execute
from results_series import render as render

FORMAT = "G04.2"
HERE = Path(__file__).resolve().parent


def inventory(scope):
    manifest = HERE / "SHA256SUMS"
    entries = set()
    for line in manifest.read_text().splitlines():
        sha, name = line.split("  ", 1)
        p = HERE / name
        check(
            p.name == name and not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest() == sha,
            "series digest",
        )
        entries.add(name)
    check({p.name for p in HERE.glob("*.py")} | {"series.sh"} <= entries, "unlisted code")
    keys, v, rows, _ = run04.inventory()
    jobs = study.grid(rows, scope)
    structure = study.summary(jobs)
    check(
        (structure["blocks"], structure["terminal_slots"], structure["max_terminal_slots"])
        == ((928, 5696, 7488) if scope == "all" else (560, 4480, 6272)),
        "series design drift",
    )
    return (
        dict(
            keys,
            format=FORMAT,
            scope=scope,
            g04_pack=keys["pack"],
            pack=hashlib.sha256(manifest.read_bytes()).hexdigest(),
            structure=structure,
        ),
        v,
        rows,
        jobs,
    )


if __name__ == "__main__":
    run04.main(sys.modules[__name__])
