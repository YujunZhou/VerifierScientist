"""The first batch uses an advisory total, with separate opt-in site limits."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vs import cli
from vs.dispatch import Queue
from vs.report import publish


class ScreenBudget(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.tmp = Path(d.name).resolve()
        self.root = self.tmp / "run"
        (self.tmp / "config.json").write_text('{"model_type":"qwen3_5"}')
        (self.tmp / "test.safetensors").touch()
        self.args = [
            "init",
            "--root",
            str(self.root),
            "--model",
            str(self.tmp),
            "--max-jobs",
            "2",
        ]

    def test_reference_does_not_stop_or_duplicate_the_batch(self):
        cli.main(self.args)
        q = Queue(self.root)
        self.assertNotIn("gpu_hours", q.info()["limits"])
        self.assertIsNone(q.info()["budget_seconds"])
        cfg = cli.load_run(self.root)
        self.assertEqual(cfg["reference_gpu_hours"], 2000)
        q.add("first", {})
        with patch("time.time", return_value=1000000) as now:
            with q.group_clock(8), Queue(self.root).group_clock(8):
                now.return_value += 115 * 3600
                self.assertEqual(q.info()["budget_notice"], "near")
                now.return_value += 12 * 3600
                self.assertEqual(q.info()["budget_notice"], "over")
                self.assertEqual(q.info()["group_gpu_hours"], 2032)
                self.assertEqual(q.run(lambda *a: {}, once=True), 1)
                self.assertEqual(q.status()["first"], "done")
            now.return_value += 3600
            self.assertEqual(q.info()["group_gpu_hours"], 2032)
        self.assertEqual(q.info()["gpu_hours"], 0)
        publish(q, cfg["batch"])
        self.assertIn("2,032", (self.root / "BUDGET.md").read_text())
        self.assertIn("超过", (self.root / "BUDGET.md").read_text())
        self.assertFalse(cfg["final"])
        self.assertFalse(cfg["reserve"])

    def test_run_shell_has_no_implicit_hard_limit(self):
        script = Path(__file__).resolve().parents[1] / "run.sh"
        env = {
            k: v
            for k, v in os.environ.items()
            if k in {"PATH", "PYTHONPATH", "HOME", "LD_LIBRARY_PATH"}
        }
        env.update(RUN=str(self.root), MODEL=str(self.tmp), MAX_JOBS="1")
        subprocess.run(["bash", str(script), "init"], env=env, check=True)
        self.assertNotIn("gpu_hours", Queue(self.root).info()["limits"])

    def test_hard_limit_independent(self):
        cli.main(self.args + ["--gpu-hours", "3000"])
        self.assertEqual(Queue(self.root).info()["limits"]["gpu_hours"], 3000)

    def test_legacy_entry_points_blocked(self):
        for args in (
            ["--scope", "full"],
            ["--scope", "pilot"],
            ["--screen-seed", "53"],
            ["--holdout", str(self.tmp)],
        ):
            with self.assertRaises((ValueError, SystemExit)):
                cli.main(self.args + args + ["--gpu-hours", "2000"])
            self.assertFalse(self.root.exists())

    def test_receipts_readable_by_another_process_after_first_fork(self):
        q = Queue(self.root)
        q.add("preflight", {})
        q.run(lambda *a: dict(passed=True))
        publish(q, "0" * 12)
        q.add("finance.R.11.null.0.R", {})
        q.run(lambda *a: {})
        publish(Queue(self.root), "0" * 12)
