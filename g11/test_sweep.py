"""Exercise the batch hand-off, including an interrupted run. No model calls."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch
from g09.store import digest, pack
from . import sweep, teach
from .protocol import SOURCES


class Sweep(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "sim"
        self.root.mkdir()
        self.meta = dict(size="4", fp={"revision": "simulated"}, n=4, batch="0" * 32)
        self.runs = []
        self.guard = threading.Lock()
        self.status = patch("g11.sweep.queue.status", return_value={"state": "final"})
        self.status.start()
        self.addCleanup(self.status.stop)
        lines = []
        for i in range(4):
            name = f"teach-{i}.json"
            data = pack({"fold": i})
            (self.root / name).write_bytes(data)
            lines.append(digest(data) + "  " + name)
        (self.root / "teach.sha256").write_text("\n".join(lines) + "\n")

    def call(self, cmd, **kwargs):
        src, target, arm = cmd[2:]
        target = Path(target)
        fold = json.loads(Path(src).read_text())["fold"]
        with self.guard:
            self.assertNotIn((str(fold), arm), self.runs)
            self.runs.append((str(fold), arm))
        target.mkdir()
        (target / arm).mkdir()
        (target / "input.json").write_bytes(
            pack(
                dict(
                    sha256=digest(Path(src).read_bytes()),
                    model=self.meta["fp"],
                    arm=arm,
                    fold=fold,
                )
            )
        )
        spec = dict(fold=fold, size=self.meta["size"])
        table = teach.summary(
            [dict(src=s, family=s, d=0.5, r=0.75, text=s) for s in SOURCES],
            ["D"] * 8,
            ["R"] * 8,
        )
        (target / arm / "eval.json").write_bytes(pack(dict(table=table)))
        teach._publish(target, spec, {arm: ({"steps": 49}, table)})

    def test_sweep(self):
        with ThreadPoolExecutor(4) as pool:
            work = [
                pool.submit(sweep.run, self.root, self.meta, i, self.call)
                for i in range(4)
            ]
            for f in work:
                f.result()
        self.assertEqual(set(self.runs), set(sweep.CELLS))
        self.assertEqual(len(self.runs), 16)
        sweep.run(self.root, self.meta, 1, self.call)
        text = (sweep.folder(self.root) / "TRAIN.txt").read_text()
        self.assertIn("state=final", text)
        self.assertIn("open U 4 4 4 0.500000 0.750000 0.500000 0.750000", text)
        self.assertEqual(text.count("ARM "), 16)
        with self.assertRaises(ValueError):
            sweep.run(self.root, {**self.meta, "batch": "different"}, 0, self.call)

    def test_corrupt(self):
        (self.root / "teach-0.json").write_text("[]")
        with self.assertRaises(ValueError):
            sweep.run(self.root, self.meta, 2, self.call)

    def test_failed_job(self):
        def fail(*a, **kw):
            raise RuntimeError("failed")

        with self.assertRaises(RuntimeError):
            sweep.run(self.root, self.meta, 1, fail)
        with self.assertRaises(ValueError):
            sweep.run(self.root, self.meta, 0, self.call)
        self.assertFalse(self.runs)

    def test_recover_training(self):
        def fail(cmd, **kwargs):
            if len(self.runs) == 2:
                target = Path(cmd[3])
                target.mkdir()
                (target / "log").write_text("interrupted")
                raise RuntimeError("simulated reboot")
            self.call(cmd, **kwargs)

        with self.assertRaises(RuntimeError):
            sweep.run(self.root, self.meta, 1, fail)
        out = sweep.folder(self.root)
        with sweep.locked(out / "node-0.lock") as ok:
            self.assertTrue(ok)
            with self.assertRaises(ValueError):
                sweep.resume(self.root, self.meta)
        sweep.resume(self.root, self.meta)
        self.assertEqual(len(list(out.glob("interrupted-*/*/log"))), 1)
        sweep.run(self.root, self.meta, 0, self.call)
        self.assertEqual(len(self.runs), 16)
        self.assertIn("state=final", (out / "TRAIN.txt").read_text())
