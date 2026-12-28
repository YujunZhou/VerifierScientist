"""CPU rehearsal of the real queue, receipts and sealing, without model calls."""

import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import dispatch_n
import dispatch44 as w
import policy_n
import study_n as suite
from test_policy_n import fake_result
import test_run04 as old


def fake(v, meters, rows, job):
    d = fake_result(job)
    for size, counts in suite.validate(d, job).items():
        meters[size].counts = counts
    return d


class Queue(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.out = StringIO()
        parent = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.root = parent / "fresh"
        models = parent / "models"
        models.mkdir()
        for cm in (
            redirect_stdout(self.out),
            patch.dict(w.os.environ, WAVE_ID="b" * 24, CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"),
            patch.object(w, "host", lambda: str(threading.get_ident())),
            patch.object(w.run, "versions", return_value={"fake": "env"}),
            patch.object(w.run.src, "project"),
            patch.object(w.run.pp, "quiet", nullcontext),
            patch.object(w.run.guided.dm, "verify", return_value=old.fake_plan({}, 2)["models"]),
            patch.object(w.run.guided, "engines", lambda *a: nullcontext({s: old.Stub(s) for s in "49"})),
            patch.object(w.flow43, "config", lambda *a: nullcontext()),
            patch.object(suite, "execute", fake),
            dispatch_n.installed(),
        ):
            stack.enter_context(cm)
        w.begin(self.root, models, 2)

    def test_progression(self):
        with self.assertRaises(ValueError):
            w.finish(self.root)
        # Cover real job counts in screen. Simulate faster later phases without charging GPUs.
        with patch.object(policy_n, "MAXIMUM", 4):
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(lambda i: w.node(self.root, i), [0, 1]))
            self.assertEqual(w.active(self.root)[0], "done")
            w.finish(self.root)
            text = self.out.getvalue()
            for phase in ("screen", "indep4", "repeat4"):
                self.assertIn("G052_BEGIN " + phase, text)
            self.assertNotIn(str(self.root), text)
            self.assertNotIn("static9", text)
            self.assertIn("WAVE_DONE diagnostics_complete", text)
            self.assertGreaterEqual(text.count("NIGHT A"), 24)
            self.assertNotIn("sensitive", text)
            receipt = next((self.root / "screen" / "receipts").glob("*.json"))
            r = w.files.read(receipt)
            r["seconds"] += 50
            import json

            receipt.write_text(json.dumps(r))
            with self.assertRaises(ValueError):
                w.finish(self.root)

    def test_halt(self):
        with patch.object(suite, "execute", side_effect=ValueError("not for logs")):
            with self.assertRaises(ValueError):
                w.node(self.root, 0)
        self.assertTrue((self.root / "screen" / "PAUSE").exists())
        self.assertFalse((self.root / "indep4").exists())
        self.assertNotIn("not for logs", self.out.getvalue())


class BatchLaunch(unittest.TestCase):
    def test_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "new"
            self.assertEqual(dispatch_n.launch_args(root, ["0"], 8), ["first"])
            with self.assertRaises(TimeoutError):
                dispatch_n.launch_args(root, ["7"], 8, window=0)
            self.assertFalse(root.exists())
            root.mkdir()
            for invalid in ([], ["-1"], ["8"], ["1", "2"], ["01"], ["x"]):
                with self.assertRaises(ValueError):
                    dispatch_n.launch_args(root, invalid, 8, window=0)
            with self.assertRaises(ValueError):
                dispatch_n.launch_args(root, ["0"], 8)
            (root / "SESSION.json").write_text("{}")
            with patch.object(w, "initial", return_value=dict(nodes=8)):
                self.assertEqual(dispatch_n.launch_args(root, ["7"], 8), ["node", "7"])
                with self.assertRaises(ValueError):
                    dispatch_n.launch_args(root, ["4"], 7)

    def test_legacy_scope(self):
        with (
            patch.dict(w.os.environ, G052_ID="0" * 24, G052_OUT="/tmp/g05-" + "0" * 24),
            patch.object(w.sys, "argv", ["cli", "launch", "0"]),
        ):
            with self.assertRaises(SystemExit):
                dispatch_n.main()
        with patch.object(w.sys, "argv", ["cli", "transition"]):
            with self.assertRaises(SystemExit):
                dispatch_n.main()

    def test_probe_uses_sandbox(self):
        with (
            patch.object(dispatch_n, "sandbox_probe") as stub,
            patch.object(suite, "inventory", return_value=({}, None, {"test": None}, {})),
            patch.object(w.run, "versions"),
            patch.object(w.run.guided.dm, "verify"),
            tempfile.TemporaryDirectory() as root,
            patch.dict(w.os.environ, MODELS=root),
        ):
            with redirect_stdout(StringIO()):
                dispatch_n.preflight()
            stub.assert_called_once_with(None, {"test": None})
