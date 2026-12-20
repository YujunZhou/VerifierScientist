"""Read-only local consistency check for the report directory."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import stat

from .dispatch import _lock
from .report import ALLOWED, render


_STATUSES = {"pending", "running", "done", "skipped", "failed"}
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}")
_SENSITIVE = re.compile(
    r"password|passwd|credential|secret|api[_.-]?key|authorization|private[_.-]?key|"
    r"github_pat_|gh[pousr]_|(?:^|[_.-])(?:sk-|hf_)|(?:^|[_.-])(?:token|prompt|labels?|trace|raw|hostname)(?:$|[_.-])",
    re.I,
)


def _require(ok):
    if not ok:
        raise ValueError("本地报告结构或内容不一致")


def _safe_name(name):
    return (
        isinstance(name, str) and _NAME.fullmatch(name) and not _SENSITIVE.search(name)
    )


def _json(data):
    def unique(pairs):
        d = dict(pairs)
        _require(len(d) == len(pairs))
        return d

    obj = json.loads(data.decode("utf8"), object_pairs_hook=unique)
    _require(
        isinstance(obj, dict)
        and type(obj.get("version")) is int
        and obj["version"] == 1
    )
    return obj


def _summary(data):
    s = _json(data)
    _require(s.keys() == {"version", "demo", "batch", "counts", "rows"})
    _require(
        type(s["demo"]) is bool
        and isinstance(s["batch"], str)
        and re.fullmatch("[0-9a-f]{12}", s["batch"])
    )
    _require(
        isinstance(s["counts"], dict)
        and s["counts"].keys() <= _STATUSES
        and all(type(n) is int and n >= 0 for n in s["counts"].values())
    )
    _require(isinstance(s["rows"], dict))
    metrics = ALLOWED | {"sealed", "selected"}
    prefixes = {"", "train", "eval", "complete_inputs"} | {
        "probe." + k
        for k in (
            "boundary",
            "delivery",
            "both",
            "original",
            "template",
            "length",
            "excerpt",
        )
    }
    for name, row in s["rows"].items():
        _require(
            _safe_name(name)
            and isinstance(row, dict)
            and row.get("status") in _STATUSES
        )
        if "sealed" in row:
            _require(row["sealed"] == 1 and set(row) == {"sealed", "status"})
        for k, x in row.items():
            if k != "status":
                prefix, _, metric = k.rpartition(".")
                _require(
                    not k.startswith(".") and prefix in prefixes and metric in metrics
                )
                _require(x is None or type(x) in (int, float) and math.isfinite(x))
    _require(Counter(s["counts"]) == Counter(r["status"] for r in s["rows"].values()))
    return s


def _read(directory, name):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
        data = stream.read(64 * 1024 * 1024 + 1)
        _require(len(data) == info.st_size <= 64 * 1024 * 1024)
        return data


def _snapshot(root):
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with _lock(root / ".outbox.lock"):
        folder = os.open(root / "outbox", flags)
        try:
            names = set(os.listdir(folder))
            _require(
                {"INDEX.md", "DECISIONS.md", "summary.json"}
                == names - {"reports", "PILOT.md"}
            )
            files = {k: _read(folder, k) for k in names - {"reports"}}
            if "reports" in names:
                reports = os.open("reports", flags, dir_fd=folder)
                try:
                    for name in os.listdir(reports):
                        _require(name.endswith(".md") and _safe_name(name[:-3]))
                        files["reports/" + name] = _read(reports, name)
                finally:
                    os.close(reports)
        finally:
            os.close(folder)
    summary = _summary(files.pop("summary.json"))
    # Render again from validated fields. Reject additions even inside allowed files.
    expected = {name: text.encode("utf8") for name, text in render(summary).items()}
    _require(files == expected)
    files["summary.json"] = (
        json.dumps(summary, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    return files, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    if not (args.root / "outbox").is_dir():
        parser.error("missing outbox")
    files, summary = _snapshot(args.root)
    print("local check OK", summary["batch"], len(files), "files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
