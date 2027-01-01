"""Synthetic dispatch tests. No model, task bundle, or external service."""

import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from g09 import design, fleet, native

from . import ha, plan, programs, summary
from . import queue as q


def mock_execute(j, ctx, models, data):
    src, mod = j["src"], j["module"]
    cost = {"calls": 2, "cut": 0, "prompt": 4, "generated": 6}
    if mod == "draft":
        return {"A": "initial", "_stats": {"A_bad": 0}}, cost
    if mod == "revise":
        gate = plan.gate(ctx["discovery"] + ctx["records"])
        gate["active"] = 1
        return {
            **{k: k for k in (*plan.METHODS, "a0", "a1", "a2", "a3")},
            "_stats": {"active": 1},
            "_gate": gate,
        }, cost
    hints = programs.hints(j, ctx.get("own", {}), ctx.get("other", {}))
    rows = {}
    layer = j["flow"][:2] if src == "H" else src
    for arm in hints:
        r = dict.fromkeys(summary._columns(src, layer), 0)
        ok = int(
            (arm == "K" and j["state"] % 4 != 2) or (arm == "F" and j["state"] % 4 == 2)
        )
        r.update(
            ok=ok,
            wrong=1 - ok,
            post_error=1 - ok,
            need=int(j["state"] >= 4),
            risk=int(layer.startswith("P")),
            request="PRIVATE",
            trace="PRIVATE",
            look=1,
        )
        rows[arm] = [r, r]
    return rows, cost


def old_jobs(history):
    return [] if history else [{"stage": "s0", "i": i} for i in range(16)]


def fake_old():
    return patch.multiple(
        design,
        jobs=old_jobs,
        report=lambda h: "G09_DATA 合成=1\n",
        run=lambda m, j: {"i": j["i"]},
        validate=lambda *args: None,
    )


def simulated(name):
    return nullcontext(None)


class Queue(unittest.TestCase):
    def setUp(self):
        self.root = (
            Path(self.enterContext(tempfile.TemporaryDirectory())) / "g10-mock00"
        )
        self.enterContext(patch.object(ha, "prepare", return_value="h"))
        self.enterContext(patch.object(native, "prepare", return_value="d"))
        self.enterContext(fake_old())

    def test_shared_start_and_recovery(self):
        p = self.root
        with self.assertRaises(ValueError):
            q.start(p, 26)
        m = q.start(p, 25)
        self.assertEqual(q.status(p, m)["g09"], "work")
        self.assertEqual(q.read_meta(p), m)
        with self.assertRaises(ValueError):
            q.start(p, 1)
        with q.locked(p / "node-0.lock"), q.session(p) as c:
            with self.assertRaises(ValueError):
                q.resume(p, m)
            with self.assertRaises(FileExistsError):
                q.dispatch(p, 0, simulated)
            with q.txn(p, c, m):
                first = q.claim(c, 0, "W", 2)
                q.claim(c, 2, "R", 1)
                q.abandoned(c, p, 3)
                self.assertEqual(
                    c.execute(
                        "select count(*) from work where owner is not null"
                    ).fetchone()[0],
                    2,
                )
                q.commit(c, 0, [(s, i, j, None, {}, "error") for s, i, j, _ in first])
                self.assertEqual(q.stages(c)["W0"]["paused"], 1)
        q.resume(p, m)
        self.assertEqual(q.status(p, m)["stages"]["W0"]["paused"], 0)
        self.assertTrue(q.check_report((p / "LATEST.txt").read_text()))
        with self.assertRaises(ValueError):
            q.dispatch(p, 25, simulated)
        with self.assertRaises(ValueError):
            q.thaw(q.freeze(m) + b"x")

    def test_arms_and_branch(self):
        full = {"route": "full", "misused": 1, "active": 1}
        slim = {"route": "limited", "misused": 0, "active": 0}
        self.assertEqual(
            set(programs.after("W", {9: full, 4: full}, True)),
            {"W" + x for x in "MPALJB"},
        )
        self.assertEqual(set(programs.after("R", {9: slim, 4: slim})), {"RM", "RJ"})
        self.assertEqual(
            set(
                programs.after(
                    "W", {9: dict(slim, route="reach"), 4: dict(slim, route="reach")}
                )
            ),
            {"WM", "WQ"},
        )
        self.assertEqual(len(programs.after("R", {9: slim, 4: slim})["RM"]), 256)
        self.assertEqual(
            "".join(programs.preferred(i, 25, True) for i in range(5, 25)),
            "W" * 8 + "R" * 6 + "H" * 3 + "U" * 3,
        )
        self.assertEqual(
            "".join(programs.preferred(i, 25, False) for i in range(25)),
            "W" * 10 + "R" * 8 + "H" * 4 + "U" * 3,
        )

    def test_one_original_node_and_all_paused(self):
        p = self.root
        m = q.start(p, 1)
        with q.session(p) as c, q.txn(p, c, m):
            c.execute("update stages set paused=1,errors=2,ended=started")
        with redirect_stdout(StringIO()), self.assertRaises(ValueError):
            q.dispatch(p, 0, simulated, poll=0.005)
        self.assertEqual(fleet.status(p / "g09")["phase"], "done")
        text = (p / "LATEST.txt").read_text()
        self.assertIn("state=partial", text)
        self.assertTrue(q.check_report(text))
        self.assertFalse(q.check_report(text.replace("nodes=1", "nodes=2")))

    def test_reach_provides_only_public_fact(self):
        from . import worlds

        j = plan.job("R", "Q", 1, 9, state=4)
        seen = []

        def ask(size, system, text, *args):
            seen.append((size, text))
            return '{"note":"check the ticket"}' if size == 9 else '{"commit":[]}'

        rows = worlds.run(j, programs.hints(j, {}, {}), ask, None)
        self.assertEqual(len([x for x in seen if x[0] == 9]), 2)
        self.assertEqual([r[0]["look"] for r in rows.values()], [0, 1, 1])
        stats = {}
        summary.add(stats, j, rows)
        self.assertTrue(summary.render("RQ", stats))

    def test_concurrent_last_proposals_and_replay(self):
        root = self.root
        m = q.start(root, 25, False)
        with q.session(root) as c, q.txn(root, c, m):
            finished = []
            for src in ("R", "W"):
                key = src + "v"
                jobs = [plan.job(src, "revise", 0, t) for t in plan.TEAMS]
                q.schedule(c, key, jobs)
                c.execute("update work set owner=2 where stage=?", (key,))
                q.put(c, "cost/" + src + "0", {"ms": 5, "positions": 1})
                for i, j in enumerate(jobs):
                    record = {
                        "_gate": {
                            "best": "K",
                            "route": "full",
                            "active": 1,
                            "flows": 3,
                            "misused": 1,
                        },
                        "_stats": {"active": 1},
                    }
                    finished.append((key, i, j, record, {"ms": 5}, None))
            q.commit(c, 2, finished)
            self.assertTrue(set(q.get(c, "gate")) == {"R", "W"})
            self.assertTrue(
                all(src + k in q.stages(c) for src in "RW" for k in "MPLABJ")
            )
            self.assertTrue(q.get(c, "locked"))

    def test_g09_transient_failure_recovers_even_for_one_node(self):
        p = self.root
        m = q.start(p, 1)
        with q.session(p) as c, q.txn(p, c, m):
            c.execute("update stages set paused=1,errors=1,ended=started")
        count = [0]

        def fail_once(model, job):
            count[0] += 1
            if count[0] == 1:
                raise ValueError("temporary")
            return {"i": job["i"]}

        with (
            redirect_stdout(StringIO()),
            patch.object(design, "run", fail_once),
            self.assertRaises(ValueError),
        ):
            q.dispatch(p, 0, simulated, poll=0.001)
        self.assertEqual(fleet.status(p / "g09")["phase"], "done")
        self.assertEqual(fleet.status(p / "g09")["faults"], 1)
        self.assertEqual(q.status(p, m)["g10"], "partial")

    def test_node_crash_cache_and_idempotence(self):
        p = self.root
        m = q.start(p, 3, False)
        with q.session(p) as c, q.txn(p, c, m):
            item = q.claim(c, 0, "W", 1)[0]
            resumed = q.claim(c, 1, "W", 1)[0]
            self.assertNotEqual(item[1], resumed[1])
            with q.locked(p / "node-1.lock"):
                q.abandoned(c, p, 2)
                retry = q.claim(c, 2, "W", 1)[0]
            self.assertEqual(item, retry)
            with patch.object(programs, "execute", mock_execute):
                value = q.execute(retry, None, p)
            q.commit(c, 2, [value])
            self.assertEqual(q.stages(c)["W0"]["done"], 1)
        with patch.object(q, "time", return_value=q.time() + 12 * 3600):
            self.assertEqual(q.status(p, m)["g10"], "running")
            with (
                patch.object(q, "publish", side_effect=OSError("interrupted")),
                self.assertRaises(OSError),
            ):
                q.save(p, m)
        self.assertEqual(q.save(p, m), "running")
        self.assertTrue(q.check_report((p / "LATEST.txt").read_text()))
        self.assertFalse((p / "g09").exists())
