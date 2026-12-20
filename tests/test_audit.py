"""Local file checks only, with an invented report."""

from collections import Counter
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from vs.report import render
from vs import audit

BATCH = "a0123456789b"


class AuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.root = self.base / "work"
        self.out = self.root / "outbox"
        (self.out / "reports").mkdir(parents=True)
        (self.root / "raw.txt").write_text("do not publish")
        self.report = self.out / "reports/finance.R.11.7.md"
        self.rows = {
            "finance.R.11.7": {
                "status": "done",
                "eval.C": 1.0,
                "seconds": None,
                "passed": 1,
            }
        }
        self.write()

    def write(self):
        summary = dict(
            version=1,
            batch=BATCH,
            demo=True,
            counts=Counter(r["status"] for r in self.rows.values()),
            rows=self.rows,
        )
        (self.out / "summary.json").write_text(json.dumps(summary))
        for name, data in render(summary).items():
            (self.out / name).write_text(data)

    def check_invalid(self):
        with self.assertRaises((ValueError, OSError)):
            audit._snapshot(self.root)

    def test_local_only(self):
        with (
            patch("subprocess.Popen", side_effect=AssertionError("no subprocess")),
            patch("socket.socket", side_effect=AssertionError("no network")),
        ):
            files, report = audit._snapshot(self.root)
            self.assertEqual(report["batch"], BATCH)
            self.assertEqual(len(files), 4)
            self.assertNotIn("raw.txt", files)
            self.assertEqual(audit.main(["--root", str(self.root)]), 0)

    def test_refuse_remote_arguments(self):
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            audit.main(["--root", str(self.root), "--remote", "example"])

    def test_refuse_links_extra_files_or_untrusted_markdown(self):
        original = self.report.rename(self.root / "private")
        self.report.symlink_to(original)
        self.check_invalid()
        self.report.unlink()
        os.link(original, self.report)
        self.check_invalid()
        self.report.unlink()
        original.rename(self.report)
        reports = self.report.parent.rename(self.root / "hidden")
        self.report.parent.symlink_to(reports)
        self.check_invalid()
        self.report.parent.unlink()
        reports.rename(self.report.parent)
        (self.out / ".git").mkdir()
        self.check_invalid()
        (self.out / ".git").rmdir()
        self.report.write_text("raw text")
        self.check_invalid()

    def test_refuse_secret_or_nested_fields(self):
        for row in [
            {"status": "pending", "x": 5},
            {"status": "pending", "x": "raw"},
            {"status": "pending", "token": 12},
            {"status": "pending", "x": [0]},
            {"status": "pending", "x": float("nan")},
        ]:
            self.rows["daily_life"] = row
            self.write()
            self.check_invalid()

    def test_sealed_row_cannot_leak_metrics(self):
        self.rows["target.finance.R"] = {"status": "done", "sealed": 1, "eval.C": 0}
        self.write()
        self.check_invalid()
