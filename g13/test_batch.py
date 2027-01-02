"""Integration of the real CLI, queue and sealed results without an inference process."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import os
import sys
import tempfile
import unittest
from unittest.mock import patch
from . import __main__ as cli, plan, fleet, report, train
from g09.store import pack


def simulate(job, root, fp, devices):
    n = len(plan.test_keys(job["fold"])) * len(plan.STREAMS)
    rows = [[1, 0, 0, 0, 1.0] for _ in range(n)]
    m = job["method"]
    rec = dict(views={"main": rows}, cost={"calls": 1})
    if m == "base":
        for k in ("draft", "revised_minimal", "review", "rewrite", "mismatch", "five"):
            rec["views"][k] = rows
        rec["controls"] = {s: [0] * 10 for s in plan.p.SOURCES}
    elif m in plan.CANDIDATES:
        for k in ("draft", "bare", "revised", "x", "pick"):
            rec["views"][k] = rows
        rec["rules"] = {s: [1, 1, 1, 0, 0] for s in plan.p.SOURCES}
    return rec


class Batch(unittest.TestCase):
    def run_cli(self, *args):
        stream = StringIO()
        with patch.object(sys, "argv", ["g13", *args]), redirect_stdout(stream):
            cli.main()
        return stream.getvalue()

    def test_cli_pins_subset_across_nodes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "batch"
            with (
                patch.dict(
                    os.environ,
                    dict(
                        G13_ROOT=str(root),
                        G13_METHODS="minimal",
                        G13_SIZES="9",
                        MODELS=temp + "/models",
                    ),
                    clear=False,
                ),
                patch.object(cli.backend, "verify", return_value={"v": 2}),
                patch.object(cli.backend.b, "_devices", return_value=list("01234567")),
                patch.object(cli, "dispatch", side_effect=simulate) as call,
            ):
                for k in ("G11_ROOT", "G12_ROOT", "G10_OUT", "G09_OUT"):
                    os.environ.pop(k, None)
                self.assertIn("G13_READY", self.run_cli("prepare", "2"))
                os.environ["G13_METHODS"] = "grpo"
                self.assertIn("G13_RELEASE 0 final", self.run_cli("node", "0"))
                self.assertIn("G13_RELEASE 1 final", self.run_cli("node", "1"))
                self.assertEqual(call.call_count, 12)
                s = fleet.status(root)
                self.assertEqual((s["done"], s["errors"], s["report_pending"]), (12, 0, False))
                text = (root / "LATEST.txt").read_bytes()
                self.assertIn("done=12/12", report.check_text(text, cli.version()))
                self.assertIn(b"M 9 PF minimal 0123", text)
                self.assertNotIn(b"M 4 ", text)
                with self.assertRaises(ValueError):
                    self.run_cli("prepare", "2")

    def test_receipt_reuse_and_binding(self):
        job = next(j for j in plan.jobs() if j["method"] == "ocsd")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stage = root / "test"
            folder = train.export(stage)
            folder.mkdir(parents=True)
            (folder / "config.json").write_bytes(b"{}")
            weights = folder / "weights.safetensors"
            weights.write_bytes(b"fixture")
            fp = {"revision": "test"}
            identity = train.digest(
                pack([job, fp, plan.schedule(job["fold"]), {}, "ocsd", plan.STEPS, plan.SEED])
            )
            receipt = {
                "binding": identity,
                "stage": stage.name,
                "cost": {"grad_steps": 32, "train_seconds": 120.0},
                "model": train.model.model_digest(folder),
            }
            (root / ("train-" + job["id"] + ".json")).write_bytes(pack(receipt))
            with patch.object(train.subprocess, "Popen") as start:
                self.assertEqual(
                    train.trained(root, job, fp, [], {}),
                    (folder, dict(receipt["cost"], reused_train=1)),
                )
                with self.assertRaises(ValueError):
                    train.trained(root, job, fp, [], {"R": "changed"})
                weights.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    train.trained(root, job, fp, [], {})
                start.assert_not_called()

    def test_owner_guard(self):
        import subprocess

        args = train.guarded([sys.executable, "-m", "verl.trainer.main_ppo"])
        self.assertEqual(args[3:], ["-m", "verl.trainer.main_ppo"])
        args[2] = "-1"
        child = subprocess.run(args, capture_output=True, timeout=20)
        self.assertNotEqual(child.returncode, 0)
        self.assertIn(b"lost its owner", child.stderr)

    def test_loopback_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(4):
                (root / f"policy-{i}.json").write_bytes(pack(dict(host="127.0.0.1", port=i + 2000)))
            train.verify_replicas(root)
            item = root / "policy-0.json"
            for host, port in (("127.0.0.1", 2001), ("0.0.0.0", 2000), ("127.0.0.1", 65536)):
                item.write_bytes(pack(dict(host=host, port=port)))
                with self.assertRaises(ValueError):
                    train.verify_replicas(root)
            item.unlink()
            with self.assertRaises(ValueError):
                train.verify_replicas(root)
