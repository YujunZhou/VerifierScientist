"""CPU-only tests using private local queues and independent worker processes."""

import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from vs.dispatch import FatalError, Queue


def _crash(root, ready):
    def hang(name, payload, directory):
        (directory / "incomplete").touch()
        ready.set()
        time.sleep(60)

    Queue(root).run(hang, once=True, heartbeat_seconds=0.02, lease_seconds=0.1)


def _race(root, gate, counters, overlap):
    def handler(name, payload, directory):
        with counters.get_lock():
            counters[0] += 1
            counters[1] = max(counters[1], counters[0])
            counters[2] += 1
            if counters[0] == 2:
                overlap.set()
        # Force two live claims even if shared-filesystem latency exceeds 50 ms.
        if not overlap.wait(8):
            raise FatalError("second worker could not claim a concurrent slot")
        time.sleep(0.05)
        with counters.get_lock():
            counters[0] -= 1
        return {"job": name}

    gate.wait(timeout=10)
    Queue(root).run(
        handler, poll_seconds=0.01, heartbeat_seconds=0.02, lease_seconds=0.1
    )


def _ok(name, payload, directory):
    return {"job": name}


class DispatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.q = Queue(self.root)

    def test_restart_immutable_specs_and_winning_path(self):
        self.q.add("a.b-7", {"seed": 7})
        self.q.add("b", {}, deps=["a.b-7"], priority=1)

        def handler(name, payload, directory):
            self.assertEqual(payload, {"seed": 7})
            (directory / "state").write_bytes(b"weight")
            return {"score": 0.7}

        self.assertEqual(self.q.run(handler, once=True), 1)
        q = Queue(self.root)
        q.add("a.b-7", {"seed": 7})
        self.assertEqual(q.payload("a.b-7"), {"seed": 7})
        with self.assertRaises(ValueError):
            q.add("a.b-7", {"seed": 8})
        with self.assertRaises(ValueError):
            q.add("b", {}, priority=1)
        self.assertEqual(q.status(), {"a.b-7": "done", "b": "pending"})
        self.assertEqual(q.result("a.b-7"), {"score": 0.7})
        path = q.artifacts("a.b-7") / "state"
        self.assertTrue(path.resolve().is_relative_to(self.root.resolve()))
        self.assertEqual(path.read_bytes(), b"weight")
        with self.assertRaises(RuntimeError):
            q.result("b")
        self.assertEqual(q.run(_ok), 1)
        self.assertEqual(q.result("b"), {"job": "b"})
        path.write_bytes(b"changed")
        with self.assertRaises(FatalError):
            q.artifacts("a.b-7")

    def test_tick_expands_between_claims_and_runs_when_empty(self):
        seen, scans = [], []

        def tick():
            scans.append(self.q.status())
            if not scans[-1]:
                self.q.add("backup", {}, priority=500)
                self.q.add("train", {}, priority=50)
            if scans[-1].get("train") == "done":
                self.q.add("primary", {}, deps=["train"], priority=1)

        def handler(name, *_):
            seen.append(name)
            return {}

        self.assertEqual(self.q.run(handler, tick=tick), 3)
        self.assertEqual(seen, ["train", "primary", "backup"])
        self.assertEqual(len(scans), 4)
        self.assertEqual(scans[-1]["backup"], "done")
        self.q.run(handler, tick=tick, poll_seconds=0.005, idle_seconds=0.02)
        self.assertGreater(len(scans), 5)
        prior = len(scans)
        self.q.run(
            handler,
            tick=tick,
            poll_seconds=0.005,
            idle_seconds=0.05,
            exit_when_complete=True,
        )
        self.assertEqual(len(scans), prior + 1)

    def test_failure_isolation_retry_history_and_dependency_closure(self):
        self.q.add("grandchild", {}, deps=["child"])
        self.q.add("child", {}, deps=["broken"])
        self.q.add("broken", {})
        self.q.add("fatal", {})
        self.q.add("bad_json", {})
        self.q.add("unrelated", {})
        seen = []

        def handler(name, _, directory):
            seen.append((name, directory))
            if name == "broken":
                raise OSError("transient")
            if name == "fatal":
                raise FatalError("invalid comparison")
            if name == "bad_json":
                return {"score": float("nan")}
            return {}

        self.q.run(handler)
        self.assertEqual(
            self.q.status(),
            {
                "grandchild": "skipped",
                "child": "skipped",
                "broken": "failed",
                "fatal": "failed",
                "bad_json": "failed",
                "unrelated": "done",
            },
        )
        self.assertEqual(len(set(path for name, path in seen if name == "broken")), 3)
        self.assertEqual(len(seen), 6)
        self.assertTrue(all(path.exists() for _, path in seen))
        self.assertEqual(Queue(self.root).run(handler), 0)

    def test_cycles_and_unknown_dependencies(self):
        for name in ("", ".", "..", "a/b", "a\\b", "ab\n"):
            with self.assertRaises(ValueError):
                self.q.add(name, {})
        self.q.add("x", {}, deps=["y"])
        with self.assertRaises(ValueError):
            self.q.add("y", {}, deps=["x"])
        with self.assertRaises(ValueError):
            self.q.add("z", {}, deps=["z"])
        self.assertEqual(self.q.run(_ok), 0)
        self.assertEqual(self.q.status(), {"x": "pending"})

    def test_pause_reorder_cancel_and_repeated_add(self):
        for name in ("first", "second", "cancel"):
            self.q.add(name, {})
        self.q.add("child", {}, deps=["cancel"])
        self.q.pause()
        q = Queue(self.root)
        q.cancel("cancel")
        q.reorder("second", 0)
        q.add("second", {})
        self.assertEqual(q.run(_ok), 0)
        q.resume()
        q.run(_ok, once=True)
        self.assertEqual(
            q.status(),
            {
                "first": "pending",
                "second": "done",
                "cancel": "skipped",
                "child": "skipped",
            },
        )
        with self.assertRaises(ValueError):
            self.q.cancel("second")
        with self.assertRaises(ValueError):
            self.q.reorder("second", 1)

    def test_budget_admission_selects_affordable_work(self):
        self.q.limit(gpu_hours=1, deadline=time.time() + 60, max_workers=2)
        self.q.add("expensive", {"estimate_seconds": 120})
        self.q.add("cheap", {"estimate_seconds": 1})
        self.assertEqual(self.q.run(_ok), 1)
        self.assertEqual(self.q.status(), {"expensive": "pending", "cheap": "done"})
        self.q.limit(gpu_hours=1e-12)
        self.q.add("late", {})
        self.assertEqual(Queue(self.root).run(_ok), 0)
        with self.assertRaises(FatalError):
            self.q.checkpoint()
        for bad in (
            {"max_workers": 3},
            {"gpu_hours": 1.0},
            {"deadline": float("nan")},
            {"deadline": time.time() + 200},
            {"max_workers": -1},
        ):
            with self.assertRaises(ValueError):
                self.q.limit(**bad)

    def test_group_billing_reservations_and_concurrent_timeout(self):
        self.q.limit(gpus_per_job=8, actor_gpus=4, max_workers=2, gpu_hours=1)
        self.q.add("primary", {"estimate_seconds": 350})
        self.q.add("cannot_fit", {"estimate_seconds": 101})
        self.q.add("backup", {"estimate_seconds": 100})
        observations = []

        with patch("vs.dispatch.time.time", return_value=1000) as clock:

            def second(name, *_):
                clock.return_value = 1040
                info = self.q.info()
                observations.append(
                    (
                        name,
                        info["active_jobs"],
                        info["active_gpus"],
                        info["gpu_hours"],
                        self.q.budget_seconds(),
                    )
                )
                return {}

            def first(name, *_):
                clock.return_value = 1020
                Queue(self.root).run(second, once=True)
                clock.return_value = 1050
                return {}

            self.q.run(first, once=True)
            self.assertEqual(observations, [("backup", 2, 16, 480 / 3600, 195)])
            info = Queue(self.root).info()
            self.assertEqual(info["active_gpus"], 0)
            self.assertEqual(info["gpu_hours"], 560 / 3600)
            self.assertEqual(info["jobs"]["primary"]["attempts"][0]["gpus"], 8)
            self.assertEqual(self.q.status()["cannot_fit"], "pending")
            self.assertEqual(self.q.budget_seconds(), 380)

    def test_group_deadline_is_wall_time_not_gpu_time(self):
        with patch("vs.dispatch.time.time", return_value=1000):
            self.q.limit(gpus_per_job=4, actor_gpus=2, deadline=1010, gpu_hours=2)
            self.q.add("over", {"estimate_seconds": 11})
            self.q.add("fits", {"estimate_seconds": 10})
            self.assertEqual(self.q.budget_seconds(), 10)
            self.assertEqual(self.q.run(_ok), 1)
            self.assertEqual(self.q.status(), {"over": "pending", "fits": "done"})
            self.q.pause()
            self.q.check_budget()
            with patch("vs.dispatch.time.time", return_value=1010):
                with self.assertRaises(FatalError):
                    self.q.check_budget()

    def test_cannot_publish_unchecked_overrun_or_start_another_group(self):
        self.q.limit(gpus_per_job=8, actor_gpus=4, gpu_hours=1)
        self.q.add("over", {"estimate_seconds": 450})
        self.q.add("later", {})
        with patch("vs.dispatch.time.time", return_value=1000) as clock:

            def overrun(*_):
                clock.return_value = 1451
                return {}

            self.assertEqual(self.q.run(overrun, idle_seconds=900), 1)
            self.assertEqual(self.q.status(), {"over": "skipped", "later": "pending"})
            self.assertEqual(self.q.info()["gpu_hours"], 451 * 8 / 3600)
            self.assertEqual(self.q.budget_seconds(), 0)

    def test_topology_immutable_and_legacy_queue_rejected(self):
        self.q.limit(gpus_per_job=8, actor_gpus=4, max_workers=2)
        with self.assertRaises(ValueError):
            self.q.limit(gpus_per_job=4, actor_gpus=2)
        self.q.limit(max_workers=1)
        self.assertEqual(self.q.info()["limits"]["gpus_per_job"], 8)
        path = self.root / ".dispatch" / "state.json"
        path.write_text(json.dumps({"format": 1}))
        with self.assertRaisesRegex(RuntimeError, "queue format"):
            Queue(self.root).info()

    def test_duplicate_launches_and_cluster_concurrency_cap(self):
        self.q.limit(max_workers=2)
        for i in range(10):
            self.q.add(str(i), {})
        ctx = mp.get_context("spawn")
        counters = ctx.Array("i", 3)
        gate = ctx.Barrier(4)
        overlap = ctx.Event()
        workers = [
            ctx.Process(target=_race, args=(self.root, gate, counters, overlap))
            for _ in range(4)
        ]
        for process in workers:
            process.start()
            self.addCleanup(self._cleanup_process, process)
        for process in workers:
            process.join(15)
            self.assertEqual(process.exitcode, 0)
        self.assertEqual(counters[:], [0, 2, 10])
        self.assertEqual(set(self.q.status().values()), {"done"})

    @staticmethod
    def _cleanup_process(process):
        if process.is_alive():
            process.kill()
            process.join(5)

    def test_heartbeat_and_killed_owner_recovery(self):
        self.q.add("abandoned", {})
        ctx = mp.get_context("spawn")
        ready = ctx.Event()
        worker = ctx.Process(target=_crash, args=(self.root, ready))
        worker.start()
        self.addCleanup(self._cleanup_process, worker)
        self.assertTrue(ready.wait(10))
        time.sleep(0.25)
        self.assertEqual(self.q.run(_ok, once=True), 0)
        self.assertEqual(self.q.status()["abandoned"], "running")
        self._cleanup_process(worker)
        time.sleep(0.15)
        self.assertEqual(self.q.run(_ok, once=True), 1)
        self.assertEqual(self.q.result("abandoned"), {"job": "abandoned"})
        self.assertFalse((self.q.artifacts("abandoned") / "incomplete").exists())
        self.assertEqual(len(list(self.root.rglob("incomplete"))), 1)

    def test_snapshot_isolation_and_strict_json_identity(self):
        self.q.add("a", {"x": True, "data": [1, 2]})
        self.q.add("a", {"data": [1, 2], "x": True})
        with self.assertRaises(ValueError):
            self.q.add("a", {"data": [1, 2], "x": 1})
        local = self.q.payload("a")
        local["data"].append(3)
        self.assertEqual(self.q.payload("a")["data"], [1, 2])
        self.q.limit(gpu_hours=2)
        self.q.info()["limits"]["gpu_hours"] = 0
        self.q.checkpoint()

    def test_pause_during_execution_retains_finished_work(self):
        self.q.add("a", {})
        self.q.add("b", {})

        def pause(*_):
            self.q.pause()
            return {"ok": True}

        self.assertEqual(self.q.run(pause), 1)
        self.assertEqual(self.q.status(), {"a": "done", "b": "pending"})
        self.q.resume()
        self.assertEqual(self.q.run(_ok), 1)

    def test_budget_interrupt_is_separate_from_failures(self):
        self.q.add("a", {})
        self.q.add("b", {}, deps=["a"])

        def exhausted(*_):
            self.q.limit(deadline=time.time() - 1)
            self.q.checkpoint()
            return {}

        self.q.run(exhausted)
        self.assertEqual(self.q.status(), {"a": "skipped", "b": "skipped"})
        self.assertEqual(self.q.info()["jobs"]["a"]["reason"], "budget")

    def test_stale_but_held_lock_and_reservations(self):
        self.q.limit(max_workers=3, gpu_hours=1)
        self.q.add("running", {"estimate_seconds": 3500})
        self.q.add("costly", {"estimate_seconds": 200})
        self.q.add("fallback", {"estimate_seconds": 20})
        observed = []

        def stale(name, _, directory):
            # Simulate a delayed heartbeat with the kernel lock still held.
            lock = directory.parent / "owner.lock"
            os.utime(lock, times=(1, 1))
            other = Queue(self.root)
            observed.append(other.info()["stale"])
            other.run(_ok, once=True)
            observed.append(other.status())
            return {"ok": True}

        self.q.run(stale, once=True)
        self.assertEqual(
            observed,
            [
                ["running"],
                {"running": "running", "costly": "pending", "fallback": "done"},
            ],
        )
        self.assertEqual(self.q.run(_ok), 1)

    def test_replaced_token_cannot_publish(self):
        self.q.add("a", {})

        def expired(name, _, directory):
            # Force the state that would follow a lost lock and reassignment.
            path = self.root / ".dispatch" / "state.json"
            state = json.loads(path.read_text())
            state["jobs"][name]["attempts"][-1]["id"] = "replacement"
            path.write_text(json.dumps(state))
            return {"stale": True}

        with self.assertRaisesRegex(RuntimeError, "expired attempt"):
            self.q.run(expired, once=True)
        self.assertEqual(self.q.status(), {"a": "running"})
        with self.assertRaises(RuntimeError):
            self.q.result("a")

    def test_artifact_link_and_result_corruption(self):
        self.q.add("bad", {})
        self.q.add("good", {})

        def save(name, _, directory):
            if name == "bad":
                (directory / "link").symlink_to(self.root / ".dispatch" / "state.json")
            return {}

        self.assertEqual(self.q.run(save), 2)
        self.assertEqual(self.q.status(), {"bad": "failed", "good": "done"})
        (self.q.artifacts("good").parent / "result.json").write_text("{}")
        with self.assertRaises(FatalError):
            self.q.result("good")

    def test_local_cli(self):
        def cli(*args):
            proc = subprocess.run(
                [sys.executable, "-m", "vs.dispatch", os.fspath(self.root), *args],
                check=True,
                capture_output=True,
                text=True,
            )
            return json.loads(proc.stdout)

        self.q.add("job", {"private": "secret"})
        cli("pause")
        self.assertTrue(cli("status")["paused"])
        cli("limit", "--max-jobs", "1", "--gpu-hours", "2")
        cli("reorder", "job", "10")
        cli("resume")
        cli("cancel", "job")
        self.assertEqual(self.q.status()["job"], "skipped")
        self.assertNotIn("secret", repr(cli("status")))


if __name__ == "__main__":
    unittest.main()


class StopAndResume(unittest.TestCase):
    def test_pause_returns_job_to_queue(self):
        from vs.dispatch import Queue
        from pathlib import Path
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            q = Queue(Path(td))
            q.add("blocked", {})

            def pause(*a):
                q.pause()
                q.checkpoint()
                return {}

            q.run(pause, once=True)
            self.assertEqual(q.status()["blocked"], "pending")
            q.resume()
            q.run(lambda *a: {}, once=True)
            self.assertEqual(q.status()["blocked"], "done")
