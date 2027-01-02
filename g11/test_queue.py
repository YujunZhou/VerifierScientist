"""Local synthetic queue tests. No model, production store or real workloads."""

import json
import subprocess
import sys
import tempfile
import threading
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from time import sleep
from unittest.mock import patch

from . import queue as q


META = dict(n=3, size="4", ver="v", batch="test", source="fake")
COST = dict(calls=2, prompt=11, generated=7, cut=1)


def identity(ctx, job, models):
    return job, COST


def finish(*args):
    return None


class Queue(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "test"
        self.output = self.enterContext(redirect_stdout(StringIO()))

    def start(self, jobs, **extra):
        q.start(self.root, META, dict(stage="a", **extra), jobs)

    def work(self, node=0, execute=identity, advance=finish, workers=8):
        return q.run(
            self.root, META, node, None, execute, advance, workers=workers, poll=0.01
        )

    def test_validation_and_metadata(self):
        for bad in (
            dict(META, n=0),
            dict(META, n=26),
            dict(META, n=True),
            dict(META, size=4),
        ):
            with self.assertRaises(ValueError):
                q.start(self.root, bad, dict(stage="a"), [1])
        with self.assertRaises(ValueError):
            self.start([float("nan")])
        with self.assertRaises(ValueError):
            self.start(["x"], size="9")
        self.start(["x"])
        self.assertEqual(q.meta(self.root), META)
        with self.assertRaises(ValueError):
            self.start(["y"])
        with self.assertRaises(ValueError):
            self.work(3)
        with self.assertRaises(ValueError):
            self.work(workers=9)
        with self.assertRaises(ValueError):
            q.run(self.root, dict(META, batch="alt"), 0, None, identity, finish)
        with self.assertRaises(ValueError):
            q._thaw(q._freeze(0) + b"!")
        self.assertEqual(q.status(self.root)["done"], 0)

    def test_one_load_per_stage_and_arbitrary_json(self):
        jobs = [None, False, 7, "str", 11.5, ["unseen"], {"same": 1}, {"same": 1}] * 4
        self.start(jobs, large="x" * (20 * 1024**2))
        records = []
        seen = {}

        def execute(ctx, job, models):
            seen.setdefault(ctx["stage"], set()).add(id(ctx))
            return job, COST

        def advance(root, meta, ctx, js, values, cost):
            records.append((ctx["stage"], js, values, cost))
            if ctx["stage"] == "a":
                return dict(stage="empty"), []
            if ctx["stage"] == "empty":
                return dict(stage="b"), [1]

        with patch.object(q, "_thaw", wraps=q._thaw) as load:
            self.assertEqual(self.work(advance=advance, execute=execute), "final")
            # 只解码每阶段一份上下文，以及各位置的执行输入和结算输入输出。
            self.assertEqual(load.call_count, 3 + 3 * (len(jobs) + 1))
        self.assertEqual([r[0] for r in records], ["a", "empty", "b"])
        self.assertEqual({k: len(v) for k, v in seen.items()}, {"a": 1, "b": 1})
        self.assertEqual(records[0][1:3], (jobs, jobs))
        self.assertEqual(records[1][1:3], ([], []))
        self.assertEqual(records[2][1:3], ([1], [1]))
        self.assertEqual(records[0][3]["nodes"], 1)
        self.assertEqual(records[0][3]["calls"], 2 * len(jobs))
        self.assertEqual(records[1][3]["nodes"], 0)
        self.assertEqual(q.status(self.root)["sealed"], 3)
        self.assertEqual(self.work(advance=advance, execute=execute), "final")
        self.assertEqual(len(records), 3)
        with self.assertRaises(ValueError):
            q.resume(self.root)

    def test_live_owner_and_duplicate_node(self):
        self.start([41])
        with q.locked(self.root / "node-1.lock") as own:
            self.assertTrue(own)
            with self.assertRaises(FileExistsError):
                self.work(1)
            with self.assertRaises(ValueError):
                q.resume(self.root)
            with q.session(self.root) as c, q._txn(self.root, c, META):
                self.assertEqual(len(q._claim(c, "a", 1, 1)), 1)
                c.execute("update stages set probe=-999999")
                q._adopt(self.root, c, "a", 0, 0.01)
                self.assertEqual(q._claim(c, "a", 0, 1), [])
        self.assertEqual(self.work(), "final")
        self.assertEqual(q.status(self.root)["done"], 1)

    def test_abrupt_process_death_preserves_prior_results(self):
        self.start([10, 11, 12])
        program = """
import os,sys
from g11 import queue as q
root = sys.argv[1]
def run(ctx, job, models):
    if job == 11:
        os._exit(71)
    return job*2, dict(calls=1,prompt=0,generated=0,cut=0)
q.run(root,q.meta(root),0,None,run,lambda *a:None,workers=1,poll=.01)
"""
        proc = subprocess.run(
            [sys.executable, "-B", "-c", program, str(self.root)],
            cwd=Path(__file__).resolve().parents[1],
            timeout=10,
        )
        self.assertEqual(proc.returncode, 71)
        self.assertEqual(q.status(self.root)["done"], 1)
        seen, outputs = [], []

        def execute(ctx, job, models):
            seen.append(job)
            return job * 2, COST

        def advance(root, meta, ctx, jobs, values, cost):
            outputs.extend(values)

        self.assertEqual(self.work(2, execute, advance), "final")
        self.assertEqual(sorted(seen), [11, 12])
        self.assertEqual(outputs, [20, 22, 24])
        self.assertEqual(q.status(self.root)["cost"]["nodes"], 2)

    def test_concurrent_nodes_seal_once(self):
        self.start(list(range(42)))
        barrier = threading.Barrier(3, timeout=10)
        calls = []
        completions = []

        def execute(ctx, job, models):
            if job < 3:
                barrier.wait()
            sleep(0.001 * ((job + 1) % 3))
            calls.append((ctx["stage"], job))
            return job**2, COST

        def advance(root, meta, ctx, jobs, values, cost):
            # 结算时无 DB 锁，status 能并行读，不能有新阶段混入。
            completions.append((q.status(root)["stage"], values, cost))
            if ctx["stage"] == "a":
                return dict(stage="b"), list(range(15))

        with ThreadPoolExecutor(max_workers=3) as pool:
            outcomes = list(
                pool.map(lambda i: self.work(i, execute, advance, 1), range(3))
            )
        self.assertEqual(outcomes, ["final"] * 3)
        self.assertEqual(len(calls), len(set(calls)))
        self.assertEqual(len(calls), 57)
        self.assertEqual([x[0] for x in completions], ["a", "b"])
        for count, (_, values, cost) in zip([42, 15], completions, strict=True):
            self.assertEqual(values, [i * i for i in range(count)])
            self.assertEqual(cost["nodes"], 3)
            self.assertEqual(cost["generated"], count * 7)
        self.assertEqual(q.status(self.root)["sealed"], 2)

    def test_execute_fault_drains_workers_then_resume(self):
        self.start(list(range(8)))
        barrier = threading.Barrier(8, timeout=10)
        seen = []
        final = []

        def execute(ctx, job, models):
            seen.append(job)
            barrier.wait()
            if job == 3:
                raise RuntimeError("NEVER_PUBLISH")
            if job == 4:
                return job, dict(COST, prompt=True)
            if job == 6:
                return float("nan"), COST
            sleep(0.005)
            return job, COST

        self.assertEqual(self.work(execute=execute), "paused")
        s = q.status(self.root)
        self.assertEqual((s["done"], s["errors"], s["state"]), (5, 3, "paused"))
        self.assertNotIn("NEVER_PUBLISH", json.dumps(s) + self.output.getvalue())
        self.assertEqual(self.work(2), "paused")
        self.assertEqual(q.resume(self.root)["state"], "running")

        def retry(ctx, job, models):
            seen.append(job)
            return job, dict(COST, calls=0, cut=2)

        def advance(root, meta, ctx, jobs, values, cost):
            final.extend(values)

        self.assertEqual(self.work(1, retry, advance), "final")
        self.assertEqual(Counter(seen), Counter(list(range(8)) + [3, 4, 6]))
        self.assertEqual(final, list(range(8)))
        s = q.status(self.root)
        self.assertEqual((s["cost"]["calls"], s["cost"]["cut"]), (10, 11))
        self.assertEqual(s["errors"], 3)

    def test_reduction_error_and_atomic_schedule_rollback(self):
        self.start([3, 5, 9])
        attempts = []
        seen = []

        def execute(ctx, job, models):
            seen.append(job)
            return job, COST

        def advance(root, meta, ctx, jobs, values, cost):
            attempts.append((values, cost))
            if len(attempts) == 1:
                raise ValueError("PRIVATE_DATA")
            if len(attempts) == 2:
                return dict(stage="a"), [99]  # 同名阶段写入失败，旧阶段不能标已封存。

        for n in [1, 2]:
            self.assertEqual(self.work(0, execute, advance), "paused")
            s = q.status(self.root)
            self.assertEqual((s["done"], s["errors"], s["sealed"]), (3, n, 0))
            self.assertEqual(q.resume(self.root)["done"], 3)
        self.assertEqual(self.work(2, execute, advance), "final")
        self.assertEqual(sorted(seen), [3, 5, 9])
        self.assertEqual(attempts, [attempts[0]] * 3)
        self.assertEqual(q.status(self.root)["sealed"], 1)
        self.assertNotIn("PRIVATE_DATA", self.output.getvalue())

    def test_interrupted_reducer_adopted_without_new_inference(self):
        self.start([1, 2, 3])
        program = """
import os,sys
from g11 import queue as q
root = sys.argv[1]
def execute(ctx, job, models):
    return job, dict(calls=1,prompt=0,generated=0,cut=0)
q.run(root,q.meta(root),0,None,execute,lambda *a:os._exit(72),poll=.01)
"""
        proc = subprocess.run(
            [sys.executable, "-B", "-c", program, str(self.root)],
            cwd=Path(__file__).resolve().parents[1],
            timeout=10,
        )
        self.assertEqual(proc.returncode, 72)
        before = q.status(self.root)
        self.assertEqual(
            (before["state"], before["sealed"], before["done"]), ("running", 0, 3)
        )
        receipts = []

        def advance(root, meta, ctx, jobs, values, cost):
            receipts.append((jobs, values, cost))

        def unexpected(*args):
            raise AssertionError("do not repeat committed work")

        self.assertEqual(self.work(1, unexpected, advance), "final")
        self.assertEqual(receipts, [([1, 2, 3], [1, 2, 3], before["cost"])])

    def test_corrupt_context_pauses_before_calls(self):
        self.start([1])
        with q.session(self.root) as c, q._txn(self.root, c, META):
            c.execute("update contexts set data=?", (b"bad",))
        with patch.object(q, "_execute") as execute:
            self.assertEqual(self.work(), "paused")
            execute.assert_not_called()
        self.assertIn("context/", q.status(self.root)["fault"])


if __name__ == "__main__":
    unittest.main()
