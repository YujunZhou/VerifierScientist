"""Synthetic end-to-end dispatch. No model files, GPUs, network or label reads."""

from concurrent.futures import ThreadPoolExecutor
import contextlib
import io
import tempfile
import json
import re
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

import launch
import study
import results_series
import run04 as run
import test_run04 as old
import test_ab
import science05
import factors
import pairs05
import prefix_probe as pp


def simulation(v, meters, rows, job):
    s, t, i = job
    if s in study.BASE:
        return old.fake_execute(v, meters, rows, job)
    if s in ("D4", "E4"):
        main = factors.simulate(rows[t], i, s)
        repeat = factors.simulate(rows[t], i + 1000, s) if study.repeat(s, main) else None
        data = dict(main=main, repeat=repeat)
        cost = study.validate(data, rows, job)
        for k in meters:
            meters[k].counts = cost[k]
        return data
    for m in meters.values():
        m.engine = science05._Simulation()

    def acquire(v, meters, row, i, side):
        d, view = pairs05.simulate_acquire(row, i, side)
        for size, c in pairs05.validate(d, row, i, side).items():
            meters[size].counts = pp.totals([meters[size].counts, c])
        return d, view

    return study.paired(v, meters, rows, t, i, s, acquire)


def rehearse(root, rows, n=2, scope="extra", fail=None, reset=True):
    jobs = study.grid(rows, scope)
    plan = dict(old.fake_plan(jobs, n), format=launch.FORMAT, structure=study.summary(jobs), scope=scope)
    if reset:
        run.initialize(root, plan)

    def fault(v, meters, rows, job):
        if job[0] == fail:
            raise RuntimeError("synthetic-private")
        return simulation(v, meters, rows, job)

    def node(i):
        with run.fleet.locked(root / "run.lock", False), run.fleet.locked(root / f"node-{i:02}.lock", True):
            ok = run.run_node(
                root, i, list("01234567"), plan, None, rows, jobs, handlers=(fault, study.check_block)
            )
        run.try_collect(root, plan, rows, jobs, suite=launch)
        return ok

    def guided(m, x, s, **kw):
        if isinstance(m.engine, old.Stub):
            return old.old_guided(m, x, s, **kw)
        return m.engine.generate(x, json_schema=s, **kw)

    with (
        patch.object(run.pp, "quiet", contextlib.nullcontext),
        patch.object(run.src, "project"),
        patch.object(
            run.guided, "engines", lambda *a: contextlib.nullcontext({s: old.Stub(s) for s in "49"})
        ),
        patch.object(run.guided.Meter, "_guided", guided),
        ThreadPoolExecutor(max_workers=n) as pool,
    ):
        ok = list(pool.map(node, range(n)))
    if fail:
        assert not all(ok)
        return plan, jobs
    assert all(ok)
    return run.files.read(root / "SEALED.json")


class Series(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full = run.src.plan(pp.modules(run.REPO))
        cls.rows = {t: cls.full[t] for t in ("PF01", "PF02", "TD01", "TD02")}

    def test_disjoint(self):
        jobs = study.grid(self.full, "all")
        extra = study.grid(self.full, "extra")
        base = run.queue.grid(self.full)
        self.assertEqual(len(jobs), 928)
        self.assertEqual(len(extra), 560)
        self.assertTrue(set(extra).isdisjoint(base))
        self.assertEqual(extra | base, jobs)
        self.assertEqual(study.summary(jobs)["max_terminal_slots"], 7488)
        self.assertEqual(study.summary(extra)["terminal_slots"], 4480)
        self.assertEqual(sorted(t for pair in study.couples(self.full) for t in pair), sorted(self.full))
        for a, b in study.couples(self.full):
            self.assertNotEqual(self.full[a].family, self.full[b].family)
            self.assertEqual(a[:2], b[:2])
        for s in ["D4", "E4"]:
            self.assertTrue(all(i > 29 and i + 1000 < 2000 for side, t, i in extra.values() if side == s))
        with self.assertRaises(ValueError):
            study.grid(self.full, "bogus")

    def test_direction_blind(self):
        x = dict(clean=1, effect={}, C=0.5)
        for side, arms in [("D4", ("early", "both")), ("E4", ("44", "49"))]:
            a, b = arms
            self.assertFalse(study.repeat(side, {a: x, b: x}))
            for y in (dict(x, C=0.375), dict(x, C=0.625), dict(x, clean=0)):
                self.assertTrue(study.repeat(side, {a: y, b: x}))
                self.assertTrue(study.repeat(side, {a: x, b: y}))

            y = dict(x, B=0, effect=dict(role=1, D=1, extra=0))
            self.assertTrue(study.repeat(side, {a: y, b: dict(y, effect=dict(y["effect"], extra=1))}))

    def test_fixed_survives_failed_donor(self):
        meters = {k: run.guided.Meter(None) for k in "49"}
        job = ("F4", "PF01_PF02", 200)
        with (
            patch.object(study, "eligibility", return_value="seen"),
            patch.object(
                run.guided.Meter, "_guided", lambda m, x, s, **kw: m.engine.generate(x, json_schema=s, **kw)
            ),
        ):
            d = simulation(None, meters, self.rows, job)
        self.assertEqual(study.validate(d, self.rows, job), {k: m.counts for k, m in meters.items()})
        for j in range(2):
            self.assertTrue(d["fixed"][j]["4"]["scores"]["Base"])
            self.assertFalse(d["links"][j]["G"]["scores"])
        d["fixed"][0].clear()
        with self.assertRaises(ValueError):
            study.validate(d, self.rows, job)

    def test_context_boundary(self):
        def call(msg, **opts):
            payload = json.loads(msg[-1]["content"])
            if len(payload.get("history", [])) > 1:
                raise ValueError("无可用上下文，最长 32768 token")
            return payload, opts

        meter = study.Window(NS(generate=call))
        payload = dict(request="Keep", history=[1, 2, 3], tools=[])
        msg = [dict(role="system"), dict(role="user", content=json.dumps(payload))]
        self.assertEqual(meter.generate(msg, seed=13), (dict(payload, history=[3]), dict(seed=13)))
        self.assertEqual(json.loads(msg[-1]["content"]), payload)
        self.assertEqual((meter.clipped, meter.removed), (1, 2))
        for error in ("schema", "无可用上下文，最长 32768 token"):
            with (
                patch.object(meter.engine, "generate", side_effect=ValueError(error)),
                self.assertRaises(ValueError),
            ):
                meter.generate(msg)

    def test_first_page_keeps_both_directions(self):
        event = dict(role=1, extra=0, item="token", D=1)
        fail = dict(B=1, effect=event, clean=1, Y=0.2)
        win = dict(fail, B=0)
        target = dict(outcomes=[[fail, fail], [win, win]], eligible=1)

        def link(a, b):
            return dict(scores={"4": dict(picks=dict(Five=a, Revised=b))})

        d = dict(
            pairs=[[None, None, target]] * 2,
            links=[dict(G=link(0, 1), H=link(1, 0)), dict(G=link(1, 0), H=link(None, 0))],
        )
        lines = results_series.front(
            {"a": ("F4", "PF01_PF02", 200)}, {"a": d}, self.rows, {"F4": [], "F9": []}
        )
        self.assertIn("PF G 4B 2/2/2/2/1/1/1", lines)
        self.assertIn("PF H 4B 2/2/2/1/0/1/0", lines)
        missing = dict(target, outcomes=[[fail, fail], [win, dict(win, Y=None, effect={})]])
        self.assertIsNone(pairs05._contrast(missing, "同项"))
        self.assertIsNone(pairs05._contrast(missing, "Y"))

    def test_held_data_stays_private(self):
        job = ("F4", "PF01_PF02", 200)
        meters = {k: run.guided.Meter(None) for k in "49"}
        with patch.object(
            run.guided.Meter, "_guided", lambda m, x, s, **kw: m.engine.generate(x, json_schema=s, **kw)
        ):
            d = simulation(None, meters, self.rows, job)
        self.assertEqual(study.validate(d, self.rows, job), {k: m.counts for k, m in meters.items()})
        for e in d["links"]:
            for stage in ("G", "H"):
                self.assertEqual(e[stage]["reason"], "ok")
            self.assertTrue(e["reused"]["4"]["requests"] >= 4)
        self.assertNotIn("synthetic-", json.dumps(d))
        self.assertNotIn("justified?", json.dumps(d))
        d["links"][0]["reused"]["4"] = pp.usage()
        with self.assertRaises(ValueError):
            study.validate(d, self.rows, job)

    def test_seen_and_unusable(self):
        def pair(a, b):
            return ({"eligible": 1}, {"actions": [json.dumps({"final": t}) for t in (a, b)]})

        sources = [pair(1, 2), pair(3, 4)]
        self.assertEqual(study.eligibility(sources, pair(2, 5)), "seen")
        self.assertEqual(study.eligibility(sources, pair(6, 5)), "ok")
        self.assertEqual(study.eligibility([sources[0]] * 2, pair(5, 6)), "same_challenge")
        bad = ({"eligible": 0}, {})
        self.assertEqual(study.eligibility([bad, bad], bad), "no_discovery")
        self.assertEqual(study.eligibility(sources, bad), "no_pair")

    def test_recovery_and_nonduplication(self):
        rows = {t: self.full[t] for t in ("TD01", "TD02")}
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as stream:
            root = Path(d) / "run"
            plan, jobs = rehearse(root, rows, fail="D4")
            saved = {p: p.read_bytes() for p in (root / "blocks").glob("*.json")}
            self.assertEqual(len(saved), len(jobs) - 8)
            self.assertFalse((root / "SEALED.json").exists())
            run.queue.recover(root, jobs, plan)
            result = rehearse(root, rows, reset=False)
            self.assertEqual(result["meta"]["status"], "complete_after_retry")
            self.assertTrue(all(p.read_bytes() == v for p, v in saved.items()))
            self.assertEqual(stream.getvalue().count("SERIES_REPORT_BEGIN"), 1)
            for secret in [
                "synthetic-private",
                test_ab.SECRET,
                test_ab.BODY,
                "synthetic-",
                d,
                "/not-a-model",
            ]:
                self.assertNotIn(secret, stream.getvalue())
            self.assertNotIn("G04_REPORT_BEGIN", stream.getvalue())
            run.collect(root, plan, rows, jobs, suite=launch)
            self.assertEqual(stream.getvalue().count("SERIES_REPORT_END"), 2)
            self.assertFalse(list(root.rglob("*.zip")))

    def test_all_report_and_sequence(self):
        rows = {k: self.rows[k] for k in ("TD01", "TD02")}
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as output:
            result = rehearse(Path(d) / "trial", rows, scope="all")
            text = result["report"]
            self.assertEqual(output.getvalue().count("SERIES_REPORT_BEGIN"), 1)
            for phrase in (
                "SERIES_REPORT_END",
                "A/B/C 基础块",
                "TD 题/母题",
                "H与持续提醒",
                "\nC4\n",
                "\nC9\n",
                "F9 冻结",
                "H 评委9B",
            ):
                self.assertEqual(text.count(phrase), 1, phrase)
            parts = re.findall(r"^SERIES \[(\d+)/(\d+)\]", text, re.M)
            self.assertGreater(len(parts), 1)
            self.assertEqual(parts, [(str(i + 1), str(len(parts))) for i in range(len(parts))])

    def test_repeats_cannot_silently_disappear(self):
        job = ("D4", "TD01", 40)
        data = simulation(None, {s: run.guided.Meter(None) for s in "49"}, self.rows, job)
        study.validate(data, self.rows, job)
        data["repeat"] = None if data["repeat"] is not None else data["main"]
        with self.assertRaises(ValueError):
            study.validate(data, self.rows, job)

    def test_all_rows_in_denominator(self):
        x = dict(C=0.0, Y=None, clean=1, effect={})
        y = dict(x, C=1.0)
        self.assertEqual(
            results_series.delta(
                [(self.rows["TD01"], [x, x], [x, y]), (self.rows["TD02"], [x, x], [x, x])], "C"
            ),
            "25",
        )
        self.assertEqual(results_series.delta([(self.rows["TD01"], [x, x], [x, y])], "Y"), "-")

    def test_both_plans(self):
        for scope in ("all", "extra"):
            keys, _, _, _ = launch.inventory(scope)
            self.assertEqual(keys["format"], launch.FORMAT)
            self.assertEqual(keys["scope"], scope)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "test"
            models = root.parent / "models"
            models.mkdir()
            args = NS(out=root, nodes=10, models=models, mode="prepare", scope="extra")
            with (
                patch.object(run, "versions", return_value={"tested": True}),
                patch.object(run.src, "project"),
                patch.object(run.guided.dm, "verify", return_value={}),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                run.prepare(args, suite=launch)
                p, v, _, _ = run.reopen(root, suite=launch)
                self.assertEqual(p["scope"], "extra")
                self.assertEqual(len(v.join_key), 32)
                with self.assertRaises(ValueError):
                    run.reopen(root)
                with self.assertRaises(ValueError):
                    run.prepare(args, suite=launch)
