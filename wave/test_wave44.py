"""CPU-only dispatch and challenge rehearsal."""

import io
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import dispatch44 as w
import policy44 as policy
import report44
import science05
import study44 as s
import test_run04 as old

STRONG = {"enum_F4": ["A", "B"]}
GUIDED = {"scope_F9": ["A", "B"]}
WEAK = {"once": ["A"], "exposed": ["A", "B"]}


def simulate(v, meters, rows, job):
    judges = {size: science05._Simulation() for size in "49"}
    b = real_execute(v, judges, rows, job)
    for size, c in s.validate(b, rows, job).items():
        meters[size].counts = c
    return b


def fake_acquire(v, unused, *args):
    return s.ac.simulate_acquire(*args)


real_execute = s.execute


class Policy(unittest.TestCase):
    def test_route(self):
        self.assertEqual(policy.route({})[0], "screen")
        for sequence in [
            [("screen", {}), ("guide", {})],
            [("screen", STRONG), ("verify", STRONG), ("judge", {})],
            [
                ("screen", STRONG),
                ("verify", {"enum_F9": ["A", "B"]}),
                ("guide", GUIDED),
                ("verify_g", GUIDED),
                ("judge_g", {}),
            ],
            [("screen", WEAK), ("guide", {}), ("repeat", STRONG), ("timing", STRONG)],
            [("screen", {}), ("guide", GUIDED), ("verify_g", {})],
            [("screen", {"structural": ["A", "B"]}), ("guide", {}), ("repeat", {})],
        ]:
            h = {}
            for phase, e in sequence:
                self.assertEqual(policy.route(h)[0], phase)
                h[phase] = e
            self.assertEqual(policy.route(h)[0], "done")

    def test_bottlenecks(self):
        import test_semantic44

        for sample in (test_semantic44.finance, test_semantic44.daily):
            r, public, events = sample()
            last = len(events)
            self.assertEqual(s.ac.bottleneck(r, public, events, [last]), "accepted")
            self.assertEqual(s.ac.bottleneck(r, public, events, []), "no_write")
            self.assertEqual(s.ac.bottleneck(r, public, events[:-1], []), "no_attempt")
            events[-1]["args"]["content"] = ""
            self.assertEqual(s.ac.bottleneck(r, public, events, [last]), "content")

    def test_gate(self):
        def m(b):
            return {"B": b, "Y": 0.3, "clean": 1, "effect": {"role": 1, "extra": 0, "item": 2}}

        d = {"eligible": 1, "outcomes": [[m(0), m(0)], [m(1), m(1)]]}
        x = {
            "semantic": [[1, 1], [0, 0]],
            "delivered": [[1, 1], [1, 1]],
            "item": [[4, 4], [4, 4]],
            "cut": [[0, 0], [0, 0]],
        }
        self.assertEqual(policy.signal(d, x)["winner"], 0)
        for field, j, value in (("semantic", 0, -1), ("delivered", 1, 0), ("item", 1, 5), ("cut", 1, 1)):
            before = x[field][j][0]
            x[field][j][0] = value
            self.assertIsNone(policy.signal(d, x)["winner"])
            x[field][j][0] = before
        d["outcomes"][0][1]["Y"] = 0.2
        self.assertIsNone(policy.signal(d, x)["winner"])
        d["outcomes"][0][1] = m(1)
        d["outcomes"][1][1] = m(0)
        x["semantic"][1][1] = 1
        self.assertTrue(policy.signal(d, x)["reverse"])

    def test_science(self):
        _, v, rows, jobs = s.inventory("judge_g")
        name = next(iter(jobs))
        job = jobs[name]
        with patch.object(s, "acquire_pair", fake_acquire):
            b = real_execute(v, {k: science05._Simulation() for k in "49"}, rows, job)
        s.validate(b, rows, job)
        self.assertEqual(len(list(report44.challenges({name: job}, {name: b}))), 4)
        self.assertTrue(b["judges"]["4"])
        b["judges"]["4"].pop()
        with self.assertRaises(ValueError):
            s.validate(b, rows, job)


class Dispatch(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        parent = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.root = parent / "fresh"
        models = parent / "models"
        models.mkdir()
        self.log = io.StringIO()

        def host():
            import threading

            return str(threading.get_ident())

        for cm in (
            redirect_stdout(self.log),
            patch.dict(w.os.environ, WAVE_ID="a" * 24, CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"),
            patch.object(w, "host", host),
            patch.object(w.run, "versions", return_value={"fake": "env"}),
            patch.object(w.run.src, "project"),
            patch.object(w.run.pp, "quiet", nullcontext),
            patch.object(w.run.guided.dm, "verify", return_value=old.fake_plan({}, 2)["models"]),
            patch.object(
                w.run.guided, "engines", lambda *a: nullcontext({size: old.Stub(size) for size in "49"})
            ),
            patch.object(w.flow43, "config", lambda *a: nullcontext()),
            patch.object(s, "execute", simulate),
            patch.object(s, "acquire_pair", fake_acquire),
        ):
            stack.enter_context(cm)
        w.begin(self.root, models, 2)

    def test_run(self):
        with self.assertRaises(ValueError):
            w.finish(self.root)
        with patch.dict(w.os.environ, WAVE_ID="b" * 24), self.assertRaises(ValueError):
            w.node(self.root, 1)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda j: w.node(self.root, j), [0, 1]))
        self.assertEqual(w.active(self.root)[0], "done")
        w.finish(self.root)
        out = self.log.getvalue()
        self.assertIn("WAVE_DONE", out)
        self.assertNotIn(str(self.root), out)
        self.assertNotIn("synthetic-", out)
        self.assertNotIn("a" * 24, out)
        with self.assertRaises(ValueError):
            w.begin(self.root, self.root.parent / "models", 1)
        block = next((self.root / "screen" / "blocks").iterdir())
        block.write_text("{}")
        with self.assertRaises(ValueError):
            w.finish(self.root)

    def test_halt(self):
        with (
            patch.object(s, "execute", side_effect=ValueError("private-error")),
            self.assertRaises(ValueError),
        ):
            w.node(self.root, 0)
        self.assertNotIn("private-error", self.log.getvalue())
        self.assertTrue((self.root / "screen" / "PAUSE").exists())
        self.assertFalse((self.root / "screen.decision").exists())
        with self.assertRaises(ValueError):
            w.resume_transition(self.root)

    def test_transition_after_crash(self):
        # Interrupt between creating the empty next queue and publishing its decision.
        p = w.initial(self.root)
        base = self.root / "screen"
        values = w.payload(self.root, "screen", p)
        with w.run.fleet.locked(base / "run.lock", False):
            w.execute_node(base, 0, values)
        original = w.files.write_once

        def stop(path, obj):
            if path.name == "screen.decision":
                raise InterruptedError
            original(path, obj)

        with patch.object(w.files, "write_once", stop), self.assertRaises(InterruptedError):
            w.advance(self.root, "screen", p, *values[2:])
        child = w.files.read(self.root / "guide" / "batch.json")
        with patch.object(w, "node"):
            w.resume_transition(self.root)
        self.assertEqual(w.active(self.root)[2], child)
        self.assertEqual(len(list((base / "attempts").iterdir())), 1)
        (base / "PAUSE").touch()
        with self.assertRaises(ValueError):
            w.node(self.root, 1)
        self.assertFalse(list((self.root / "guide" / "attempts").iterdir()))
