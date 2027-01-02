"""合成 CPU 测试。只在私有临时目录中运行。"""

import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from g13 import fleet


def item(name, *needs):
    return dict(id=name, needs=list(needs), size="4", fold=0, method="demo")


def render(meta, jobs, results, state):
    return json.dumps([state, sorted(results)])


def worker(root, node, gate, claimed):
    def execute(job):
        key = job["id"]
        # O_EXCL detects duplicate starts independently of queue bookkeeping.
        (root / f"started-{key}").touch(exist_ok=False)
        for parent in job["needs"]:
            assert fleet.result(root, parent)["id"] == parent
        if key == "start":
            claimed.set()
            assert gate.wait(timeout=12)
        time.sleep(0.02)
        return {"id": key, "node": node, "summary": [1] * 50000}

    fleet.run(root, node, execute, render, poll=0.02)


def crash(root, node):
    fleet.run(root, node, lambda job: os._exit(41), render)


class Fleet(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "batch"
        self.meta = dict(n=3, version="demo", extra={"folds": 4})
        self.ctx = multiprocessing.get_context("spawn")

    def start(self, target, *args):
        p = self.ctx.Process(target=target, args=(self.root, *args))
        p.start()

        def cleanup():
            if p.is_alive():
                p.kill()
            p.join()

        self.addCleanup(cleanup)
        return p

    def latest(self):
        return json.loads((self.root / "LATEST.txt").read_text())

    def test_invalid_plans(self):
        for jobs in (
            [],
            [item("a"), item("a")],
            [item("../a")],
            [item("a", "b")],
            [item("a", "b"), item("b", "a")],
            [dict(item("a"), size="5")],
        ):
            with self.assertRaises(ValueError):
                fleet.prepare(self.root, self.meta, jobs)
        for n in (True, 0, 26):
            with self.assertRaises(ValueError):
                fleet.prepare(self.root, dict(self.meta, n=n), [item("x")])
        self.assertFalse(self.root.exists())

    def test_identity_priority_and_restart(self):
        jobs = [item("z", "a"), item("a"), item("b")]
        fleet.prepare(self.root, self.meta, jobs)
        self.assertEqual(fleet.metadata(self.root), self.meta)
        self.assertEqual(self.root.stat().st_mode & 0o777, 0o700)
        with self.assertRaises(FileExistsError):
            fleet.prepare(self.root, self.meta, jobs)
        with self.assertRaises(ValueError):
            fleet.run(self.root, 3, dict, render)
        with self.assertRaises(ValueError):
            fleet.run(self.root, 0, dict, render, version="other")
        order = []

        def run(job):
            order.append(job["id"])
            return {"index": len(order)}

        self.assertEqual(fleet.run(self.root, 2, run, render), "final")
        self.assertEqual(fleet.run(self.root, 0, run, render), "final")
        self.assertEqual(order, ["a", "z", "b"])
        self.assertEqual(self.latest(), ["final", ["a", "b", "z"]])
        self.assertEqual(fleet.result(self.root, "z"), {"index": 2})
        s = fleet.status(self.root)
        self.assertEqual((s["state"], s["done"], s["n_jobs"]), ("final", 3, 3))
        with self.assertRaises(ValueError):
            fleet.resume(self.root)
        other = self.root.parent / "other"
        fleet.prepare(other, self.meta, jobs)
        (self.root / "READY").write_bytes((other / "READY").read_bytes())
        with self.assertRaises(ValueError):
            fleet.status(self.root)

    def test_pause_continue_and_explicit_resume(self):
        jobs = [item("bad"), item("blocked", "bad"), item("deep", "blocked"), item("ok")]
        fleet.prepare(self.root, self.meta, jobs)
        events = []

        def fail(job):
            events.append(job["id"])
            if job["id"] == "bad":
                raise RuntimeError("private detail")
            return {}

        for node in range(2):
            self.assertEqual(fleet.run(self.root, node, fail, render), "paused")
        self.assertEqual(events, ["bad", "ok"])
        s = fleet.status(self.root)
        self.assertEqual(s["failed"], {"bad": "RuntimeError"})
        self.assertEqual(s["blocked"], ["blocked", "deep"])
        self.assertNotIn("private detail", str(s))
        self.assertEqual(self.latest(), ["paused", ["ok"]])
        with self.assertRaises(KeyError):
            fleet.result(self.root, "bad")
        self.assertEqual(fleet.resume(self.root)["state"], "running")
        self.assertEqual(fleet.run(self.root, 2, dict, render), "final")
        self.assertEqual(fleet.result(self.root, "ok"), {})
        self.assertEqual(fleet.status(self.root)["errors"], 1)

    def test_bad_return(self):
        for value in (None, {"a": float("nan")}):
            root = self.root.parent / str(value is None)
            fleet.prepare(root, self.meta, [item("bad")])
            self.assertEqual(fleet.run(root, 0, lambda j: value, render), "paused")

    def test_crash_same_or_other_node(self):
        fleet.prepare(self.root, self.meta, [item("a"), item("b", "a")])
        for node in [1, 1, 2]:
            p = self.start(crash, node)
            p.join(10)
            self.assertEqual(p.exitcode, 41)
            self.assertEqual(fleet.status(self.root)["active"], {"a": node})
        self.assertEqual(fleet.run(self.root, 0, dict, render), "final")

    def test_parallel_fanout_and_early_exit(self):
        fan = [f"child-{i}" for i in range(12)]
        jobs = [item("start"), item("end", *fan)] + [item(k, "start") for k in fan]
        fleet.prepare(self.root, self.meta, jobs)
        gate, claimed = self.ctx.Event(), self.ctx.Event()
        first = self.start(worker, 0, gate, claimed)
        self.assertTrue(claimed.wait(8))
        with self.assertRaises(FileExistsError):
            fleet.run(self.root, 0, dict, render)
        with self.assertRaises(ValueError):
            fleet.resume(self.root)
        others = [self.start(worker, n, gate, claimed) for n in (1, 2)]
        time.sleep(0.4)
        gate.set()
        for p in [first] + others:
            p.join(15)
            self.assertEqual(p.exitcode, 0)
        self.assertEqual(self.latest(), ["final", sorted(["start", "end"] + fan)])
        self.assertGreater(len({fleet.result(self.root, k)["node"] for k in fan}), 1)

    def test_last_busy_worker_is_enough(self):
        fleet.prepare(
            self.root, self.meta, [item("start"), item("mid", "start"), item("end", "mid")]
        )
        gate, claimed = self.ctx.Event(), self.ctx.Event()
        p = self.start(worker, 0, gate, claimed)
        self.assertTrue(claimed.wait(8))
        try:
            with patch.object(fleet, "sleep", side_effect=AssertionError("unneeded wait")):
                self.assertEqual(fleet.run(self.root, 1, dict, render), "running")
        finally:
            gate.set()
        p.join(10)
        self.assertEqual(p.exitcode, 0)
        self.assertEqual(fleet.status(self.root)["state"], "final")

    def test_report_recovery_only(self):
        fleet.prepare(self.root, self.meta, [item("a"), item("b")])

        def broken(m, j, r, state):
            if state == "final":
                raise RuntimeError
            return render(m, j, r, state)

        with self.assertRaises(RuntimeError):
            fleet.run(self.root, 0, dict, broken)
        self.assertEqual(self.latest(), ["running", ["a"]])
        self.assertTrue(fleet.status(self.root)["report_pending"])
        self.assertEqual(fleet.run(self.root, 1, self.fail, render), "final")
        self.assertEqual(self.latest(), ["final", ["a", "b"]])


if __name__ == "__main__":
    unittest.main()
