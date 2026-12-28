"""CPU rehearsal of the real queue, receipts and sealing, without model calls."""

import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import dispatch05
import dispatch44 as w
import policy05
import study05 as suite
import test_policy05 as sample
import test_run04 as old


def fake(v, meters, rows, job):
    side, t, i, phase = job
    flag = phase == "screen"

    def cell():
        z = dict(sample.row(), kinds=["delegate"] * 2, contact=1, fallback=0, live=1, valid=1, missing=0)
        if flag:
            z["direct_ok"] = 0
            z["arms"] = {"raw": z["arms"]["raw"], "other": z["arms"]["check"]}
        elif i > 3:
            z["arms"]["check"] = [sample.end(False), sample.end(False)]
        return z

    c = dict(
        size=side[1],
        role="router",
        budget=2048,
        prompt_tokens=3,
        generated_tokens=5,
        matched=1,
        backend="stop",
        last="tokenizer",
        finish="eos",
        removed=0,
        truncated=0,
    )
    cells = dict(first=cell()) if flag else dict(contact=cell())
    if flag and t == "PD03":
        cells["after"] = cell()
    d = dict(
        cells=cells,
        repeat=int(i == 0),
        replay=1,
        calls=[c] if flag else [c, dict(c, role="edit", budget=96)],
    )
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
            dispatch05.installed(),
        ):
            stack.enter_context(cm)
        w.begin(self.root, models, 2)

    def test_advance(self):
        with self.assertRaises(ValueError):
            w.finish(self.root)
        route = policy05.route
        with patch.object(policy05, "route", lambda hist: route(hist, "full")):
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(lambda i: w.node(self.root, i), [0, 1]))
            self.assertEqual(w.active(self.root)[0], "done")
            w.finish(self.root)
            text = self.out.getvalue()
            self.assertIn("G05_BEGIN static4", text)
            self.assertIn("WAVE_DONE replication_reported", text)
            self.assertNotIn(str(self.root), text)
            b = next((self.root / "screen" / "blocks").glob("*.json"))
            b.write_text("{}")
            with self.assertRaises(ValueError):
                w.finish(self.root)

    def test_halt(self):
        with patch.object(suite, "execute", side_effect=ValueError("not for logs")):
            with self.assertRaises(ValueError):
                w.node(self.root, 0)
        self.assertTrue((self.root / "screen" / "PAUSE").exists())
        self.assertFalse((self.root / "static9").exists())
        self.assertNotIn("not for logs", self.out.getvalue())

    # Run the real entry/exit decisions in addition to the artificial positive fork above.
    def test_measurement_only(self):
        self.assertEqual(suite.DESIGN, ("screen",))
        self.assertEqual(policy05.CALIBRATION, "diagnostic")
        w.node(self.root, 0)
        self.assertFalse((self.root / "static9").exists())
        w.finish(self.root)
        text = self.out.getvalue()
        self.assertIn("WAVE_DONE measurement_only", text)
        self.assertIn("object_transition", text)
        self.assertIn("eligible_transition", text)
        self.assertNotIn('"rescue":', text)
        self.assertNotIn('"safe":', text)
        report = text.split("G05_BEGIN screen", 1)[1].split("G05_END screen", 1)[0]
        self.assertEqual(report.splitlines()[0], "")

    def test_preflight(self):
        with patch.dict(w.os.environ, MODELS=str(self.root.parent / "models")):
            dispatch05.preflight()
        self.assertIn("G05_PREFLIGHT_OK", self.out.getvalue())
        w.run.src.project.assert_called()
        w.run.versions.assert_called()
        w.run.guided.dm.verify.assert_called()
        with patch.dict(w.os.environ, MODELS="relative"), self.assertRaises(ValueError):
            dispatch05.preflight()
