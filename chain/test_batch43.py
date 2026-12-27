"""Exercise both queues without any GPUs, prompts, source payloads or historical outputs."""

from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import patch
import io
import tempfile
import unittest
import flow43 as c
import test_series
import test_run04 as old
import test_roster43 as plain


class Run(unittest.TestCase):
    def trial(self, case):
        root = self.root
        nodes = 2
        fp = old.fake_plan({}, nodes)["models"]
        fp["4"]["tokenizer"] = fp["9"]["tokenizer"] = "f" * 64

        def simulate(v, ms, rows, job):
            if case in ("failure", "schema") and job[0] == "A4":
                raise ValueError("G04 schema mismatch" if case == "schema" else "private")
            return test_series.simulation(v, ms, rows, job)

        def simple(v, ms, rows, job):
            s, t, i = job
            x = plain.Fixture(
                plain.demo,
                split=t[0],
                case="c7" if rows[t].c7 else "counter" if rows[t].counter else "ordinary",
            )
            x.row.domain = rows[t].domain
            x.row.alias = t
            x.row.family = rows[t].family
            x.v.join_key = b"synthetic-test"
            for k, m in ms.items():
                m.engine = x.engines[k]
            return execute_plain(x.v, ms, {t: x.row}, job)

        def guided(m, x, s, **kw):
            if isinstance(m.engine, old.Stub):
                return old.old_guided(m, x, s, **kw)
            return m.engine.generate(x, json_schema=s, **kw)

        execute_plain = c.roster43.execute
        calls = []

        def config(v, p):
            calls.append(p["scope"])
            return nullcontext()

        with (
            patch.dict(c.os.environ, CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"),
            patch.object(c.run, "versions", return_value={"x": "y"}),
            patch.object(c.run.src, "project"),
            patch.object(c.run.pp, "quiet", nullcontext),
            patch.object(c.guided.dm, "verify", return_value=fp),
            patch.object(c.guided, "engines", lambda *a: nullcontext({s: old.Stub(s) for s in "49"})),
            patch.object(c.guided.Meter, "_guided", guided),
            patch.object(c, "config", config),
            patch.object(c.study, "execute", simulate),
            patch.object(c.roster43, "execute", simple),
            patch.object(c, "pilot_ok", return_value=case != "truncated"),
            redirect_stdout(self.log),
        ):
            scope = "plain" if case == "plain" else "core"
            c.dispatch(root, scope, self.models, nodes, "d" * 24, fp)
            picked = "core" if case == "core" else "plain"
            batch = root / picked
            self.assertFalse((batch / "SEALED.json").exists())
            self.assertEqual(len(list((batch / "blocks").glob("*.json"))), 8 if picked == "core" else 0)
            with self.assertRaises(ValueError):
                c.perform(root, "finish")
            c.perform(root, "node", 1)
            c.perform(root, "finish")
            final = c.files.read(batch / "SEALED.json")
            self.assertEqual(final["meta"]["status"], "complete")
            self.assertEqual(final["meta"]["structure"]["blocks"], 216 if picked == "core" else 112)
            self.assertIn("CHAIN_REPORT_END", final["report"])
            self.assertNotIn(str(root), final["report"])
            self.assertEqual(calls, ([] if case == "plain" else ["core"]) + [picked])

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name) / "run"
        self.root.mkdir()
        self.models = Path(d.name) / "models"
        self.models.mkdir()
        self.log = io.StringIO()

    def test_core(self):
        self.trial("core")

    def test_plain(self):
        self.trial("plain")

    def test_other_fault(self):
        with self.assertRaises(ValueError):
            self.trial("failure")
        self.assertFalse((self.root / "READY.json").exists())

    def test_pilot_mismatch(self):
        self.trial("schema")

    def test_pilot_cutoff(self):
        self.trial("truncated")
