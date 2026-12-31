"""合成键、合成规则与本地文件系统。无需模型或任务数据。"""

import os
import sys
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch

from g07.episode import require

from . import __main__ as app
from . import design as d
from . import fleet as q


def plan(stage, rows):
    if stage == "skip":
        return []
    return [(stage, i) for i in range(48 if stage == "first" else 4)]


def packs(stage, todo):
    return [todo[i : i + 2] for i in range(0, len(todo), 2)]


def feedback(stage, rows):
    return {"rule": rows["first", 0]["rule"]} if stage == "last" else {}


def mock_engines(kind):
    require(kind == "mix", "deployment")
    return nullcontext()


def execute(models, k, feed):
    if k[0] == "last":
        require(feed == {"rule": "private string"}, "feedback")
    return {"i": k[1], "rule": "private string"}


def validate(k, row):
    require(row == {"i": k[1], "rule": "private string"}, "invalid row")


def render(meta, history, rows, receipts, status, reason, elapsed, missing=None):
    return f"G08_BEGIN {status} {len(rows)}\n"


def check(text):
    _, status, n = text.split()
    return status, int(n)


def replace(path, obj):
    path.unlink()
    q.put(path, obj)


class Fleet(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())) / "g08-sample"
        self.output = self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(q, "version", return_value="0" * 16))
        self.enterContext(patch.object(app.native, "prepare", return_value="mock"))
        self.enterContext(patch.multiple(app.report, render=render, check=check))
        self.enterContext(
            patch.multiple(
                d,
                STAGES=("first", "skip", "last"),
                plan=plan,
                packs=packs,
                feedback=feedback,
                validate_row=validate,
            )
        )

    def complete(self):
        meta = q.start(self.root, 25, "mock")
        app.dispatch(self.root, 24, mock_engines, execute)
        return meta

    def test_twelve_hours_still_claims_and_advances(self):
        meta = q.start(self.root, 1, "mock")
        q.put(self.root / "start", q.time() - 43200)
        self.assertEqual(q.cycle(self.root, meta, 0, None, execute, 0.01), 52)
        self.assertEqual(q.read(self.root / "end"), {"count": 2, "reason": "exhausted"})
        self.assertFalse((self.root / "halt").exists())

    def test_concurrent_claims_and_owner_counts(self):
        meta = q.start(self.root, 25, "mock")
        gate = Barrier(3, timeout=10)
        seen = []

        def run(models, key, feed):
            seen.append(key)
            return execute(models, key, feed)

        def launch(node):
            def engines(kind):
                gate.wait()
                return mock_engines(kind)

            app.dispatch(self.root, node, engines, run, poll=0.01)

        with ThreadPoolExecutor(3) as pool:
            list(pool.map(launch, [1, 7, 23]))
        self.assertEqual(Counter(seen), Counter(plan("first", {}) + plan("last", {})))
        app.collect(self.root)
        app.collect(self.root)
        receipts = q.records(self.root, meta)
        self.assertEqual(set(receipts), {1, 7, 23})
        self.assertEqual(sum(r["n"] for r in receipts.values()), 52)
        self.assertNotIn("private string", self.output.getvalue())
        owner = max(receipts, key=lambda i: receipts[i]["n"])
        other = next(i for i in receipts if i != owner)
        for i, change in [(owner, -1), (other, 1)]:
            item = receipts[i]
            replace(self.root / "closed" / str(i), dict(item, n=item["n"] + change))
        with self.assertRaisesRegex(ValueError, "accounting"):
            app.collect(self.root)

    def test_no_reclaim_after_lost_node(self):
        meta = q.start(self.root, 2, "mock")
        claim = self.root / "0/claim/0"
        q.put(claim, 1)
        with patch.object(q, "STALL_SECONDS", 0.01):
            self.assertEqual(q.cycle(self.root, meta, 0, None, execute, 0.005), 46)
        self.assertEqual(q.read(claim), 1)
        self.assertFalse((self.root / "0/done/0").exists())
        self.assertTrue((self.root / "halt").exists())
        self.assertFalse((self.root / "0/snapshot").exists())

    def test_partial_excludes_incomplete_wave(self):
        q.start(self.root, 1, "mock")

        def fail(models, k, feed):
            if k == ("last", 2):
                raise RuntimeError("injected")
            return execute(models, k, feed)

        with self.assertRaises(RuntimeError):
            app.dispatch(self.root, 0, mock_engines, fail)
        with self.assertRaises(ValueError):
            app.dispatch(self.root, 0, mock_engines, execute)
        with self.assertRaises(ValueError):
            app.collect(self.root)
        app.collect(self.root, True)
        self.assertEqual(
            check((self.root / "G08_PARTIAL.txt").read_text()), ("partial", 48)
        )
        self.assertFalse((self.root / "G08_REPORT.txt").exists())
        (self.root / "closed/0").unlink()
        with self.assertRaises(ValueError):
            app.collect(self.root, True)

    def test_salvage(self):
        self.complete()
        with self.assertRaises(ValueError):
            app.salvage(self.root)
        (self.root / "closed/24").unlink()
        with self.assertRaises(ValueError):
            app.collect(self.root)
        app.salvage(self.root)
        self.assertEqual(
            check((self.root / "G08_SALVAGE.txt").read_text()), ("partial", 52)
        )
        replace(self.root / "1/snapshot", [])
        with self.assertRaises(ValueError):
            app.salvage(self.root)

    def test_external_halt_fails_node(self):
        q.start(self.root, 1, "mock")
        with (
            patch.object(
                q, "cycle", lambda *args: q.put(self.root / "halt", [0, "idle"])
            ),
            self.assertRaises(ValueError),
        ):
            app.dispatch(self.root, 0, mock_engines, execute)
        self.assertEqual(q.read(self.root / "closed/0")["status"], "failed")

    def test_stale_temp_does_not_block(self):
        self.complete()
        (self.root / "G08_REPORT.txt.part").write_text("incomplete")
        app.collect(self.root)
        app.collect(self.root)
        self.assertEqual(
            check((self.root / "G08_REPORT.txt").read_text()), ("closed", 52)
        )

    def test_missing_or_forged_wave(self):
        self.complete()
        with (
            patch.object(
                d, "plan", lambda s, r: [(s, 0)] if s == "skip" else plan(s, r)
            ),
            self.assertRaisesRegex(ValueError, "skipped"),
        ):
            app.collect(self.root)
        path = self.root / "1/plan"
        spec = q.read(path)
        replace(path, dict(spec, feedback={"rule": "wrong"}))
        with self.assertRaises(ValueError):
            app.collect(self.root)
        replace(path, spec)
        replace(self.root / "end", {"count": 1, "reason": "exhausted"})
        with self.assertRaises(ValueError):
            app.collect(self.root)

    def test_model_checks_before_ready(self):
        from . import tasks

        meta = q.start(self.root, 2, "mock")
        pair = SimpleNamespace(
            small=SimpleNamespace(tokenizer="4"), large=SimpleNamespace(tokenizer="9")
        )
        checked = []

        def verify(tokenizer):
            checked.append(tokenizer)
            require(tokenizer == "4", "length mismatch")

        with (
            patch.object(tasks, "check_lengths", verify),
            self.assertRaisesRegex(ValueError, "length mismatch"),
        ):
            app.dispatch(self.root, 0, lambda _: nullcontext(pair), execute)
        self.assertEqual(checked, ["4", "9"])
        self.assertFalse((self.root / "ready/0").exists())
        self.assertFalse((self.root / "halt").exists())
        with self.assertRaises(FileExistsError):
            app.dispatch(self.root, 0, mock_engines, execute)
        app.dispatch(self.root, 1, mock_engines, execute)
        receipts = q.records(self.root, meta)
        self.assertEqual([r["n"] for r in receipts.values()], [0, 52])
        app.collect(self.root)

    def test_cli(self):
        self.addCleanup(os.umask, os.umask(0o077))
        model = self.root.parent / "models"
        model.mkdir()
        with (
            patch.dict(
                os.environ, G08_OUT=str(self.root), P7_OUT="", MODELS=str(model)
            ),
            patch.object(sys, "argv", ["g08", "prepare", "1"]),
        ):
            app.main()
            self.assertEqual(q.get_meta(self.root)["nodes"], 1)
            with self.assertRaises(ValueError):
                app.main()
        with patch.object(sys, "argv", ["g08", "check"]):
            with patch.object(sys, "stdin", StringIO("G08_BEGIN closed 52\n")):
                app.main()
                self.assertIn("G08_CHECKED", self.output.getvalue())
            for data in ("G08_BEGIN closed 52" + " " * 100000, "中文 closed 52"):
                with (
                    patch.object(sys, "stdin", StringIO(data)),
                    self.assertRaisesRegex(ValueError, "invalid report"),
                ):
                    app.main()

    def test_rejects_invalid_receipt_times(self):
        self.complete()
        path = self.root / "closed/24"
        receipt = q.read(path)
        replace(path, dict(receipt, seconds=0, end=receipt["start"] - 1))
        with self.assertRaises(ValueError):
            app.collect(self.root)

    def test_recomputes_snapshots_and_validates_receipts(self):
        self.complete()
        for rel in ["started/24", "ready/24", "closed/24", "0/snapshot", "0/done/1"]:
            with self.subTest(rel=rel):
                path = self.root / rel
                old = q.read(path)
                replace(path, [])
                try:
                    with self.assertRaises(ValueError):
                        app.collect(self.root)
                finally:
                    replace(path, old)
        with self.assertRaises(ValueError):
            app.collect(self.root, True)
        app.collect(self.root)

    def test_bad_partition_rejected_before_claims(self):
        with (
            patch.object(d, "packs", lambda stage, todo: [todo[:-1], todo[:1]]),
            self.assertRaisesRegex(ValueError, "invalid partition"),
        ):
            q.start(self.root, 1, "mock")
        self.assertFalse((self.root / "0/plan").exists())

    def test_output_and_allocation(self):
        for invalid in (0, 26, True, -1):
            with self.assertRaises(ValueError):
                q.start(self.root, invalid, "mock")
        with patch.dict(os.environ, G08_OUT=str(self.root), P7_OUT=""):
            self.assertEqual(app.folder(), self.root.resolve())
            for old in (self.root, self.root.parent, self.root / "other"):
                os.environ["P7_OUT"] = str(old)
                with self.assertRaises(ValueError):
                    app.folder()
        self.complete()
        with self.assertRaises(FileExistsError):
            q.start(self.root, 1, "mock")
        app.status(self.root)
        self.assertIn("G08_STATUS 25 1 1 1", self.output.getvalue())
        self.assertNotIn("private string", self.output.getvalue())
