"""Exercise the bundled entry point without opening real evaluation material."""

import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import unpack
from vs import cli, runtime
from vs.dispatch import Queue

ROOT = Path(__file__).resolve().parents[1]


class Bundled(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.temp = Path(folder.name).resolve()
        self.root = self.temp / "run"
        (self.temp / "config.json").write_text('{"model_type":"qwen3_5"}')
        (self.temp / "mock.safetensors").touch()
        self.args = [
            "init",
            "--root",
            str(self.root),
            "--model",
            str(self.temp),
            "--max-jobs",
            "1",
            "--gpu-hours",
            "1",
        ]

    def test_no_checkout_paths_or_separate_inputs_required(self):
        env = {
            k: v
            for k, v in os.environ.items()
            if k in {"PYTHONPATH", "PATH", "HOME", "LD_LIBRARY_PATH"}
        }
        env.update(
            RUN=str(self.root),
            MODEL=str(self.temp),
            MAX_JOBS="1",
            GPU_HOURS="1",
            BUNDLED_HOLDOUT="1",
            CUDA_VISIBLE_DEVICES="",
        )
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
        subprocess.run(
            ["bash", str(ROOT / "run.sh"), "init"], env=env, cwd=self.temp, check=True
        )
        cfg = cli.load_run(self.root)
        self.assertTrue(cfg["final"])
        self.assertIsNone(cfg["holdout"])
        self.assertEqual(len(cfg["bundled_holdout_sha256"]), 64)
        self.assertEqual(Path(cfg["data"]), self.root / "inputs" / "sources")
        self.assertFalse(list(self.root.rglob("train_r.txt")))
        self.assertEqual(Queue(self.root).status(), {})
        self.assertEqual(set(cfg["pins"]), {"finance", "daily_life"})

    def test_default_source_only_and_pilot(self):
        cli.main(self.args + ["--scope", "pilot"])
        cfg = cli.load_run(self.root)
        self.assertFalse(cfg["final"])
        self.assertIsNone(cfg["bundled_holdout_sha256"])
        self.assertFalse(list(self.root.rglob("train_r.txt")))

    def test_invalid_settings_and_bad_archive_leave_root_reusable(self):
        with self.assertRaises(ValueError):
            cli.main(self.args + ["--bundled-holdout", "--scope", "pilot"])
        self.assertFalse(self.root.exists())
        bad = self.temp / "bad"
        bad.mkdir()
        (bad / "SHA256SUMS").write_text("a" * 64 + "  sources.tar.gz\n")
        (bad / "sources.tar.gz").write_bytes(b"damaged")
        with (
            patch.object(unpack, "BUNDLES", bad),
            self.assertRaisesRegex(ValueError, "Checksum mismatch"),
        ):
            cli.main(self.args)
        self.assertFalse(self.root.exists())

    def test_missing_holdout_fails_before_creating_campaign(self):
        bad = self.temp / "incomplete"
        bad.mkdir()
        (bad / "SHA256SUMS").write_bytes((unpack.BUNDLES / "SHA256SUMS").read_bytes())
        (bad / "sources.tar.gz").write_bytes(
            (unpack.BUNDLES / "sources.tar.gz").read_bytes()
        )
        with (
            patch.object(unpack, "BUNDLES", bad),
            self.assertRaisesRegex(ValueError, "holdout"),
        ):
            cli.main(self.args + ["--bundled-holdout"])
        self.assertFalse(self.root.exists())

    def test_only_after_seal_and_only_temporary(self):
        cli.main(self.args + ["--bundled-holdout"])
        cfg = cli.load_run(self.root)
        q = Queue(self.root)
        handler = runtime.Handler(q, cfg)
        p = dict(kind="holdout", domain="finance")
        out = self.temp / "job"
        out.mkdir()
        opened = []

        def fake_install(src, folder, kind, *, expected):
            self.assertEqual(expected, cfg["bundled_holdout_sha256"])
            self.assertEqual(kind, "holdout")
            opened.append(folder)
            base = folder / kind
            (base / "daily_life").mkdir(parents=True)
            return base

        def fake_export(root, dest, domain):
            self.assertEqual(root, opened[0] / "holdout" / "daily_life")
            self.assertTrue(root.is_dir())
            self.assertEqual(domain, "daily_life")
            return {"target": ["stub"]}

        with (
            patch.object(unpack, "install", side_effect=fake_install),
            patch("vs.harness.prepare_target", side_effect=fake_export),
        ):
            with self.assertRaises(runtime.FatalError):
                handler("early", p, out)
            self.assertFalse(opened)
            q.add("seal", {})

            def seal(name, payload, folder):
                runtime.put(folder / "lock.json", {})
                return dict(fingerprint=runtime.fingerprint(folder / "lock.json"))

            q.run(seal)
            self.assertEqual(handler("late", p, out)["count"], 1)
            self.assertEqual(len(opened), 1)
            self.assertFalse(opened[0].exists())

    def test_manifest_change_cannot_redirect_delayed_install(self):
        data = b"changed after initialization"
        (self.temp / "holdout.tar.gz").write_bytes(data)
        (self.temp / "SHA256SUMS").write_text(
            hashlib.sha256(data).hexdigest() + "  holdout.tar.gz\n"
        )
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            unpack.install(
                self.temp, self.temp / "external", "holdout", expected="a" * 64
            )
