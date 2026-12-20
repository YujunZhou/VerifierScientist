"""Synthetic tests for the operator handoff. No network or actual model files."""

import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from scripts import models, sync_context, unpack

ROOT = Path(__file__).resolve().parents[1]


class Handoff(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name).resolve()

    def test_models(self):
        body = b"fixture"
        f = self.tmp / "model"
        f.mkdir()
        (f / "config.json").write_bytes(body)
        (f / "weights.safetensors").write_bytes(body)
        files = {
            "config.json": [7, "git:" + hashlib.sha1(b"blob 7\0fixture").hexdigest()],
            "weights.safetensors": [7, hashlib.sha256(body).hexdigest()],
        }
        spec = {"revision": "a" * 40, "files": files}
        with patch("huggingface_hub.snapshot_download") as get:
            models.stage(models.PRIMARY, spec, f, True)
            self.assertEqual(get.call_args.kwargs["revision"], spec["revision"])
            self.assertFalse(get.call_args.kwargs["token"])
            models.stage(models.PRIMARY, spec, f, False)
            self.assertEqual(get.call_count, 1)
        (f / "config.json").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            models.verify(f, files)
        with self.assertRaises(ValueError):
            models.stage("fixture", spec, ROOT / "models", False)

    def test_lock(self):
        lock = json.loads((ROOT / "scripts/models.lock.json").read_text())
        self.assertEqual(set(lock), {models.PRIMARY, models.OPTIONAL})
        for repo, shards in [(models.PRIMARY, 2), (models.OPTIONAL, 5)]:
            files = lock[repo]["files"]
            self.assertEqual(sum(k.endswith(".safetensors") for k in files), shards)
            self.assertTrue(
                {
                    "config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "model.safetensors.index.json",
                }
                <= files.keys()
            )
            for name, (size, identifier) in files.items():
                self.assertGreater(size, 0)
                self.assertRegex(identifier, r"^([0-9a-f]{64}|git:[0-9a-f]{40})$")

    def archive(self, extra=None):
        p = self.tmp / "sources.tar.gz"
        with tarfile.open(p, "w:gz") as a:
            for d in ["finance", "daily_life"]:
                for n in ("inventory", "manifest", "integrity"):
                    a.addfile(tarfile.TarInfo(f"sources/{d}/{n}.json"), io.BytesIO())
            if extra:
                a.addfile(tarfile.TarInfo(extra), io.BytesIO())
        (self.tmp / "SHA256SUMS").write_text(
            hashlib.sha256(p.read_bytes()).hexdigest() + "  sources.tar.gz\n"
        )

    def test_extract(self):
        dest = self.tmp / "data"
        self.archive()
        self.assertEqual(unpack.install(self.tmp, dest, "sources"), dest / "sources")
        with self.assertRaises(FileExistsError):
            unpack.install(self.tmp, dest, "sources")
        with self.assertRaises(ValueError):
            unpack.install(self.tmp, ROOT, "sources")

    def test_path_and_checksum_rejections(self):
        for extra in (
            "sources/finance/../../junk",
            "sources/other/x",
            "holdout/finance/x",
            "/abs",
        ):
            self.archive(extra)
            with self.assertRaises(ValueError):
                unpack.install(self.tmp, self.tmp / "out", "sources")
        self.archive()
        (self.tmp / "sources.tar.gz").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            unpack.install(self.tmp, self.tmp / "out", "sources")
        self.assertFalse((self.tmp / "out" / "sources").exists())

    def test_mirror_only_handoff(self):
        origin = self.tmp / "original"
        origin.mkdir()

        def git(*args):
            subprocess.run(
                [
                    "git",
                    "-c",
                    "user.name=unit",
                    "-c",
                    "user.email=unit@example.org",
                    "-c",
                    "commit.gpgsign=false",
                    *args,
                ],
                cwd=origin,
                check=True,
                capture_output=True,
            )

        git("init", "-b", "main", "--template=")
        for name in sync_context.FILES:
            (origin / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, origin / name)
        (origin / "unrelated.sh").write_text("unrelated")
        git("add", "-f", ".")
        git("commit", "-m", "initial")
        dest = self.tmp / "mirror"
        head = sync_context.mirror(dest, str(origin))
        self.assertEqual(head, sync_context.mirror(dest, str(origin)))
        self.assertFalse((dest / head / "unrelated.sh").exists())
        (origin / "coordination/STATUS.md").write_text("updated")
        git("commit", "-am", "next")
        newer = sync_context.mirror(dest, str(origin))
        self.assertNotEqual(head, newer)
        self.assertIn(newer, (dest / "CURRENT.md").read_text())
        (origin / "coordination/STATUS.md").unlink()
        git("commit", "-am", "missing")
        with self.assertRaises(subprocess.CalledProcessError):
            sync_context.mirror(dest, str(origin))
        self.assertIn(newer, (dest / "CURRENT.md").read_text())

    def test_reference_panels(self):
        for filename, n in [("endpoints", 16), ("windows", 24)]:
            with (ROOT / "results" / f"historical_{filename}.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), n)
            self.assertEqual(
                len(set((r["arm"], r["domain"], r["window"]) for r in rows)), n
            )
            for row in rows:
                self.assertIn(row["domain"], ("all", "finance", "daily_life"))
                self.assertAlmostEqual(
                    float(row["team_severe"]),
                    float(row["router_severe"]) + float(row["worker_severe"]),
                    places=6,
                )
                for k in ("completion", "state_progress", "full_rate"):
                    self.assertTrue(0 <= float(row[k]) <= 1)
