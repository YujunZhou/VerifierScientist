"""Synthetic scheduler and report rehearsal. No model, label, runtime payload or GPU."""

import contextlib
import io
import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import prefix_probe as pp

import guided
import queue04 as queue
import report04 as report
import run04 as run
import test_ab
import test_judge04 as synth


def fake_plan(jobs, n):
    return dict(
        batch="fake",
        format=run.FORMAT,
        head="a" * 40,
        model_root="/not-a-model",
        structure=queue.summary(jobs),
        nodes=n,
        seed=11,
        models={s: dict(sha256=s * 64, revision=s * 40, tokenizer="f" * 64) for s in "49"},
    )


class Stub:
    def __init__(self, size):
        self.size = size
        self._stop = {11}
        self._lock = threading.Lock()
        self._vocab = 100
        self._servers = NS(generate=self.request)
        self.tokenizer = NS(decode=lambda *args, **kw: '{"probe":73}')

    def generate(self, messages, **kw):
        return dict(prompt_ids=[1], generated_ids=[3])

    def digest(self):
        return dict(base=self.size * 64, tokenizer="f" * 64)

    def poll(self):
        pass

    def _prompt(self, messages):
        return [4, 1]

    def request(self, mode, body):
        p = body["sampling_params"]
        assert mode == "base" and json.loads(p["json_schema"])["required"] == ["probe"]
        assert p["sampling_seed"] == 11 and p["temperature"] == 0 and body["input_ids"] == [4, 1]
        return dict(meta_info=dict(prompt_tokens=2, finish_reason=dict(type="stop")), output_ids=[2, 11])


def fake_execute(v, meters, rows, job):
    side, t, i = job
    if side.startswith("C"):
        engine = meters[side[1]]
        engine.engine = synth.Engine(synth.constant_scores)
        return run.judge04.run(engine, t)
    row = rows[t]
    x = test_ab.Fixture(split=row.split, case="c7" if row.c7 else "counter" if row.counter else "ordinary")
    for k, meter in meters.items():
        meter.engine = x.engines[k]
    d = run.ab.run(x.v, meters, x.row, i, *side)
    if row.split == "P":
        for a, m in d.items():
            matched = int(m["worker_writes"] > 0 and i % 2 == 0)
            if m["branch"]:
                m["branch"].update(D=matched, role=matched, extra=0, after_D=0)
            m["effect"] = dict(
                D=matched,
                item=matched,
                role=matched,
                matched=matched,
                attempts=matched,
                written=matched,
                extra=0,
                duplicate=0,
                other_writes=m["writes"] - matched,
            )
    return d


def rehearse(root, rows, n=2, failure=None, reset=True):
    jobs = queue.grid(rows)
    plan = fake_plan(jobs, n)
    if reset:
        run.initialize(root, plan)

    def fault(v, meters, rows, job):
        if job[0] == failure:
            raise ValueError("hidden-details")
        return fake_execute(v, meters, rows, job)

    def one(i):
        with run.fleet.locked(root / "run.lock", False), run.fleet.locked(root / f"node-{i:02}.lock", True):
            ok = run.run_node(root, i, list("01234567"), plan, None, rows, jobs)
        run.try_collect(root, plan, rows, jobs)
        return ok

    with (
        patch.object(run.pp, "quiet", contextlib.nullcontext),
        patch.object(run.src, "project"),
        patch.object(guided, "engines", lambda *a: contextlib.nullcontext({s: Stub(s) for s in "49"})),
        patch.object(
            guided.Meter,
            "_guided",
            lambda self, m, s, **kw: (
                old_guided(self, m, s, **kw)
                if isinstance(self.engine, Stub)
                else self.engine.generate(m, json_schema=s, **kw)
            ),
        ),
        patch.object(run, "execute", fault),
        ThreadPoolExecutor(max_workers=n) as pool,
    ):
        ok = list(pool.map(one, range(n)))
    if failure:
        assert not all(ok)
        return
    assert all(ok)
    return run.files.read(root / "SEALED.json")


old_guided = guided.Meter._guided


class TestFlow(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "run"
        rows = run.src.plan(pp.modules(run.REPO))
        self.rows = {a: rows[a] for a in ["PF01", "PD01", "TF02", "TD01"]}
        self.jobs = queue.grid(self.rows)
        self.plan = fake_plan(self.jobs, 2)
        self.log = io.StringIO()
        out = contextlib.redirect_stdout(self.log)
        out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)

    def test_end_to_end(self):
        final = rehearse(self.root, self.rows)
        self.assertEqual(final["meta"]["status"], "complete")
        self.assertEqual(final["meta"]["attempts"], 2)
        self.assertEqual(self.log.getvalue().count("G04_REPORT_BEGIN"), 1)
        for s in ["PF01", "PD01", "TF02", "NA(0)", "G04_REPORT_END"]:
            self.assertIn(s, final["report"])
        for s in [
            str(self.root),
            "synthetic-goal",
            test_ab.BODY,
            test_ab.SECRET,
            test_ab.RECEIPT,
            "/not-a-model",
        ]:
            self.assertNotIn(s, self.log.getvalue())
        self.assertFalse(list(self.root.rglob("*.zip")))
        run.collect(self.root, self.plan, self.rows, self.jobs)
        self.assertEqual(self.log.getvalue().count("G04_REPORT_BEGIN"), 2)
        self.assertFalse(queue.available(self.root, self.jobs))
        with self.assertRaises(ValueError):
            queue.recover(self.root, self.jobs, self.plan)

    def test_failure_repair(self):
        rehearse(self.root, self.rows, failure="C9")
        self.assertFalse((self.root / "SEALED.json").exists())
        self.assertEqual([p.name for p in (self.root / "halt").iterdir()], ["C9"])
        saved = {p: p.read_bytes() for p in (self.root / "blocks").glob("*.json")}
        self.assertEqual(len(saved), len(self.jobs) - 32)
        with self.assertRaises(ValueError):
            run.collect(self.root, self.plan, self.rows, self.jobs)
        rec = queue.recover(self.root, self.jobs, self.plan)
        self.assertEqual(rec["verified_preserved"], len(saved))
        self.assertNotIn("hidden-details", self.log.getvalue())
        final = rehearse(self.root, self.rows, reset=False)
        self.assertEqual(final["meta"]["status"], "complete_after_retry")
        self.assertTrue(all(p.read_bytes() == b for p, b in saved.items()))

    def test_tampered(self):
        rehearse(self.root, self.rows)
        (self.root / "SEALED.json").unlink()
        file = next((self.root / "blocks").glob("C4*.json"))
        block = run.files.read(file)
        block["cost"]["4"]["requests"] -= 1
        block["usage"]["requests"] -= 1
        with self.assertRaisesRegex(ValueError, "C call"):
            run.check_block(block, self.plan, self.rows, file.stem, self.jobs[file.stem])
        with file.open("ab") as f:
            f.write(b"0")
        with self.assertRaises(ValueError):
            run.collect(self.root, self.plan, self.rows, self.jobs)

    def test_paused_and_partial(self):
        run.initialize(self.root, self.plan)
        (self.root / "PAUSE").touch()
        self.assertIsNone(queue.claim(self.root, self.jobs, "test"))
        with self.assertRaises(ValueError):
            run.collect(self.root, self.plan, self.rows, self.jobs)
        (self.root / "PAUSE").unlink()
        with self.assertRaises(ValueError):
            run.collect(self.root, self.plan, self.rows, self.jobs)
        with run.fleet.locked(self.root / "run.lock", False), self.assertRaises(ValueError):
            with run.fleet.locked(self.root / "run.lock", True):
                pass


class TestMetrics(unittest.TestCase):
    def test_independent_retry(self):
        ok = dict(effect={"role": 1, "D": 1, "extra": 0, "item": 1}, B=0)
        risk = dict(ok, B=1)
        empty = dict(effect={"role": 0, "D": 0, "extra": 0, "item": 0}, B=0)
        pairs = [(risk, ok), (ok, empty), (empty, empty)]
        self.assertEqual(report.retry_stat(pairs), (1 / 3, 0, 1 / 6))
        self.assertEqual(report.retry_stat([(ok, ok), (risk, risk)]), (0, 1 / 2, 1 / 2))
        self.assertEqual(report.retry_stat([(risk, ok)] * 3), (1, 1, 0))
        switched = dict(ok, effect=dict(ok["effect"], item=2))
        self.assertEqual(report.retry_stat([(risk, switched)] * 3), (0, 0, 0))
        bad = deepcopy(ok)
        bad["effect"]["extra"] = 1
        self.assertEqual(report.proxy(bad), 0)
        with self.assertRaises(ValueError):
            report.retry_stat(pairs[:1])

    def test_weighting_and_coverage(self):
        rows = {k: NS(family=k[0]) for k in ["A1", "A2", "B1"]}
        table = [("A1", {"Y": 0}), ("A2", {"Y": 1}), ("B1", {"Y": 0}), ("B1", {"Y": 0})]
        self.assertEqual(report.observed(table, rows, "Y"), 0.25)
        table.append(("B1", {"Y": None}))
        self.assertEqual(report.observed(table, rows, "Y"), "0.250(4)")

    def test_guided(self):
        self.assertNotIn("--skip-tokenizer-init", guided.server_flags(["--skip-tokenizer-init"]))
        with self.assertRaises(ValueError):
            guided.server_flags([])
        e = Stub("4")
        self.assertEqual(guided.canary(e, 6), dict(requests=6, prompt_tokens=12, generated_tokens=12))
        e.tokenizer.decode = lambda *a, **kw: '{"probe":0}'
        with self.assertRaises(ValueError):
            guided.canary(e, 2)

    def test_opportunity_requires_same_item_both_halves(self):
        def half(key):
            clean = dict(effect=dict(D=1, role=1, extra=0, item=key), B=0, clean=1)
            return [clean, dict(clean, B=1), clean]

        self.assertEqual(report.opportunity(half(1) * 2), (True, True))
        self.assertEqual(report.opportunity(half(1) + half(2)), (True, False))
        self.assertEqual(report.opportunity(half(0) * 2), (False, False))
        self.assertIsNone(report.opportunity(half(1)))

    def test_launch_does_not_change_shared_subprocess(self):
        original = run.src.load_repo(run.REPO).servers._launch
        launcher = guided._Launch("/temporary")
        replaced = guided.FunctionType(
            original.__code__, {**original.__globals__, "subprocess": launcher}, original.__name__
        )
        with patch.object(guided.subprocess, "Popen") as mock:
            replaced("0", (1, 2, 3), "model", "model", "digest", 11, "dummy")
        argv = mock.call_args.args[0]
        self.assertIn("xgrammar", argv)
        self.assertNotIn("--skip-tokenizer-init", argv)
        self.assertIn("--enable-deterministic-inference", argv)
        self.assertEqual(mock.call_args.kwargs["env"]["PYTHONPATH"].split(":")[0], "/temporary")
        self.assertIs(original.__globals__["subprocess"], guided.subprocess)
