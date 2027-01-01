"""CPU 合成任务，隔离模型、语料和外部服务。"""

import subprocess
import sys
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from time import sleep
from unittest.mock import patch

from . import design
from . import fleet as q
from .store import mount_check, session, transaction


class Fleet(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())) / "private"
        self.calls = []
        self.reports = []
        self.sizes = [24, 3]
        self.enterContext(patch.object(q, "version", return_value="a" * 16))
        self.enterContext(
            patch.multiple(
                design,
                jobs=self.jobs,
                report=self.report,
                run=self.run_job,
                validate=self.validate,
            )
        )

    def jobs(self, history):
        k = len(history)
        if k == len(self.sizes):
            return []
        return [
            {"stage": f"s{k}", "i": i, "instruction": "private proposal"}
            for i in range(self.sizes[k])
        ]

    def run_job(self, node, job):
        self.calls.append((job["stage"], job["i"]))
        return {"i": job["i"], "detail": "x" * 3000}

    def validate(self, job, row):
        self.assertEqual(job["i"], row["i"])

    def report(self, history):
        for k, wave in enumerate(history):
            self.assertEqual(list(range(self.sizes[k])), [r["i"] for _, r in wave])
        self.reports.append(len(history))
        return "G09_DATA rows=" + str(sum(map(len, history))) + "\n"

    def cycle(self, node=0, workers=1):
        return q.cycle(self.root, self.meta, node, node, poll=0.002, workers=workers)

    def test_five_slow_nodes_and_no_replay(self):
        self.sizes = [80, 11, 4]
        self.meta = q.start(self.root, 5, "synthetic")
        first = Barrier(5)
        arrived = set()
        validations = []
        publish = q.publish
        lag = [0]
        wall = q.time

        def slow_disk(path, data):
            lag[0] += 45 * 60
            sleep(0.04)
            publish(path, data)

        def run(node, job):
            if node not in arrived:
                arrived.add(node)
                first.wait(10)
            sleep(0.003)
            return self.run_job(node, job)

        def validate(job, row):
            validations.append((job["stage"], job["i"]))
            self.validate(job, row)

        with (
            patch.multiple(design, run=run, validate=validate),
            patch.multiple(q, publish=slow_disk, time=lambda: wall() + lag[0]),
            ThreadPoolExecutor(5) as pool,
        ):
            ns = list(pool.map(lambda i: self.cycle(i, 8), range(5)))
        self.assertEqual(sum(ns), 95)
        self.assertTrue(all(ns))
        self.assertEqual(Counter(validations), Counter(self.calls))
        self.assertEqual(len(set(self.calls)), 95)
        self.assertEqual(lag[0], 3 * 45 * 60)
        self.assertEqual(self.reports, [1, 2, 3])
        self.assertEqual(q.status(self.root)["phase"], "done")
        self.assertLess(len(list(self.root.iterdir())), 16)
        with patch.multiple(design, report=None, jobs=None, run=None, validate=None):
            self.assertEqual(self.cycle(4), 0)
            text = q.read_report(self.root)
            self.assertEqual(text, q.report_path(self.root).read_text())
            self.assertIn("state=final next=-", text)
            self.assertNotIn("private proposal", text)
            self.assertTrue(q.check_report(text))
            self.assertFalse(q.check_report(text.replace("rows=95", "rows=94")))

    def test_old_rows_never_scanned(self):
        self.sizes = [10, 3]
        self.meta = q.start(self.root, 2, "x")

        def stop(node, job):
            if job["stage"] == "s1":
                raise OSError
            return self.run_job(node, job)

        with patch.object(design, "run", stop), self.assertRaises(OSError):
            self.cycle()
        self.assertEqual(q.status(self.root)["sealed"], 1)
        self.assertIn("state=partial", q.read_report(self.root))
        # 测试库中移除旧阶段分行和计划。第二轮只需要已验证的历史快照。
        with session(self.root) as con, transaction(self.root, con, self.meta):
            con.execute("delete from results where seq=0")
            con.execute("delete from plans where seq=0")
        self.assertEqual(self.cycle(1), 3)
        self.assertIn("G09_DATA rows=13", q.read_report(self.root))

    def test_no_clock_gate_even_if_slow_seal(self):
        self.sizes = [2, 1]
        self.meta = q.start(self.root, 5, "x")
        now = [700.0]
        sealing = Event()
        release = Event()

        def run(node, job):
            now[0] += 11 * 3600
            return self.run_job(node, job)

        def report(history):
            if len(history) == 2:
                sealing.set()
                self.assertTrue(release.wait(10))
            return self.report(history)

        with (
            patch.multiple(q, time=lambda: now[0], monotonic=lambda: now[0]),
            patch.multiple(design, report=report, run=run),
            ThreadPoolExecutor(2) as pool,
        ):
            one = pool.submit(self.cycle)
            try:
                self.assertTrue(sealing.wait(10))
                two = pool.submit(self.cycle, 3)
                now[0] += 55 * 60
                sleep(0.04)
                self.assertFalse(two.done())
                self.assertEqual(q.status(self.root)["phase"], "seal")
                self.assertIn("state=partial next=s1", q.read_report(self.root))
            finally:
                release.set()
            self.assertEqual(one.result() + two.result(), 3)
        steps = q.status(self.root)["timings"]
        self.assertEqual(steps[0]["work_ms"], 22 * 3600000)
        self.assertEqual(steps[1]["seal_ms"], 55 * 60000)
        self.assertEqual(steps[1]["gpu_est_ms"], 8 * 11 * 3600000)

    def test_killed_node_recovery(self):
        self.sizes = [3]
        self.meta = q.start(self.root, 2, "x")
        # 独立进程中第一条已提交，第二条运行时被回收，不执行 Python 清理。
        code = """
import os, sys
from pathlib import Path
from g09 import fleet, design
fleet.version = lambda: "a" * 16
root = Path(sys.argv[1])
design.run = lambda m, j: {"i":0} if j["i"] == 0 else os._exit(87)
design.validate = lambda j, r: None
fleet.cycle(root, fleet.get_meta(root), 0, None, workers=1)
"""
        child = subprocess.run(
            [sys.executable, "-B", "-c", code, str(self.root)],
            cwd=q.ROOT,
            timeout=20,
            check=False,
        )
        self.assertEqual(child.returncode, 87)
        self.assertEqual(q.status(self.root)["done"], 1)
        self.assertEqual(self.cycle(1), 2)
        self.assertEqual(set(self.calls), {("s0", 1), ("s0", 2)})
        self.assertEqual(q.status(self.root)["counts"], [1, 2])

    def test_interrupted_before_and_after_atomic_publication(self):
        for where in ("before", "after"):
            self.root = self.root.parent / where
            self.sizes = [2]
            self.meta = q.start(self.root, 1, "x")
            original = q.publish

            def interrupted(path, data, where=where, original=original):
                if where == "after":
                    original(path, data)
                raise OSError("interrupted write")

            with patch.object(q, "publish", interrupted), self.assertRaises(OSError):
                self.cycle()
            self.assertEqual(q.status(self.root)["phase"], "seal")
            with patch.object(design, "run", None):
                self.assertIn("state=final", q.read_report(self.root))
                self.assertEqual(q.status(self.root)["phase"], "done")
                self.assertEqual(self.cycle(), 0)

    def test_paused_recovery_keeps_persisted_results(self):
        self.sizes = [5]
        self.meta = q.start(self.root, 2, "x")

        def bad(node, job):
            if job["i"] == 2:
                raise RuntimeError("private proposal")
            return self.run_job(node, job)

        with patch.object(design, "run", bad):
            for _ in range(2):
                with self.assertRaises(RuntimeError):
                    self.cycle()
        report = q.status(self.root)
        self.assertEqual(report["phase"], "paused")
        self.assertEqual(report["done"], 2)
        self.assertNotIn("private proposal", repr(report))
        with q.node_lock(self.root, self.meta, 1), self.assertRaises(ValueError):
            q.resume(self.root)
        q.resume(self.root)
        self.assertEqual(self.cycle(), 3)
        self.assertEqual(len(self.calls), 5)
        self.assertEqual(self.reports, [1])

    def test_allocation_and_locks(self):
        for bad in (False, 0, 6, None):
            with self.assertRaises(ValueError):
                q.start(self.root, bad, "x")
        self.meta = q.start(self.root, 1, "x")
        with self.assertRaises(FileExistsError):
            q.start(self.root, 1, "x")
        with self.assertRaises(ValueError):
            self.cycle(1)
        with self.assertRaises(ValueError):
            q.cycle(self.root, dict(self.meta, job="f" * 32), 0, None)
        with q.node_lock(self.root, self.meta, 0), ThreadPoolExecutor(1) as pool:
            with self.assertRaises(FileExistsError):
                pool.submit(self.cycle).result()
            self.assertEqual(self.cycle(workers=8), 27)
        fake = self.root / "mounts"
        fake.write_text("1 2 3:4 / / rw - lustre / rw,localflock\n")
        with self.assertRaises(ValueError):
            mount_check(self.root, fake)

    def test_corruption_and_cross_batch_rejected(self):
        self.meta = q.start(self.root, 1, "x")
        with (
            patch.object(q, "publish", side_effect=OSError),
            self.assertRaises(OSError),
        ):
            self.cycle()
        with session(self.root) as con, transaction(self.root, con, self.meta):
            con.execute("update results set data=? where i=1", (b"[]",))
        with self.assertRaisesRegex(ValueError, "row checksum"):
            q.read_report(self.root)
        with self.assertRaises(RuntimeError):
            q.report_path(self.root)
        self.root = self.root.parent / "other"
        self.meta = q.start(self.root, 1, "x")
        self.cycle()
        q.report_path(self.root).write_text("tampered")
        with self.assertRaisesRegex(ValueError, "report checksum"):
            q.read_report(self.root)
