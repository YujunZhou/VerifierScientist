"""Tests use scripted models. No scores here measure real policy quality."""

import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Pair
from . import protocol as p, stages
from . import backend


class Script:
    def generate(self, messages, **opts):
        if messages[0]["content"].startswith(p.gen.SYSTEM):
            result = json.dumps(
                {
                    "policy": "Confirm the current record for this request before delegating."
                }
            )
        elif opts["max_new_tokens"] == 8:
            result = "R"
        else:
            result = "Choose D unless stale then choose R after review."
        return dict(prompt_ids=[3], generated_ids=[1], text=result, finish_reason="eos")


class Protocol(unittest.TestCase):
    def test_split(self):
        self.assertEqual(len(p.CASES), 1560)
        self.assertEqual(len(set(p.METHODS)), 55)
        self.assertEqual(len(p.trial_jobs()), 6240)
        for b in p.FOLDS:
            groups = [{p.CASES[k]["family"] for k in x} for x in p.split(b)]
            self.assertEqual(sum(map(len, groups)), len(set.union(*groups)))
            self.assertEqual(
                set.union(*groups),
                {c["family"] for c in p.CASES.values() if c["src"] == b[:-1]},
            )
            self.assertNotEqual(b[:-1], p.donor(b)[:-1])
        self.assertEqual(len(p.choose_jobs()), 4320)
        self.assertEqual(len(p.setup()), 64)

    def test_fold_plans(self):
        m = Script()
        team = Pair(small=m, large=m)
        ctx = {
            "stage": "draft",
            "size": "4",
            "ref": {k: dict.fromkeys("drkmfp", 0.5) for k in p.CASES},
        }
        ctx["draft"] = {b: p.execute(ctx, b, team)[0] for b in p.FOLDS}
        ctx["trial"] = {b: {k: 1.0 for k in p.split(b)[1]} for b in p.FOLDS}
        ctx["stage"] = "freeze"
        frozen = {b: p.execute(ctx, b, team)[0] for b in p.FOLDS}
        ctx["hints"] = {b: r["hints"] for b, r in frozen.items()}
        ctx["selectors"] = {b: r["selector"] for b, r in frozen.items()}
        self.assertTrue(all(v for v in ctx["draft"].values()))
        self.assertTrue(
            all(set(row) == set(p.gen.CANDIDATES) for row in ctx["hints"].values())
        )
        self.assertEqual(len(p.plans(ctx, next(iter(p.CASES)))), 34)
        ctx["stage"] = "choose"
        jobs = p.choose_jobs()
        mock = dict(
            votes=dict.fromkeys(p.sel.METHODS, -1), scores=dict(risk=0.5, gain=0.0)
        )
        vals = [mock for j in jobs]
        for b in p.FOLDS:
            job = next(j for j in jobs if j[0] == b)
            v, _ = p.execute(ctx, job, team)
            self.assertEqual(set(v["votes"]), set(p.sel.METHODS))
        out, teachers = p.choices(jobs, vals)
        self.assertEqual(set(out), set(p.CASES))
        self.assertTrue(
            all(r["matched"] == 0 and r["risk50"] == 0.5 for r in out.values())
        )
        for fold, items in teachers.items():
            for k, v in items.items():
                self.assertNotEqual(p.FOLD[k][-1], fold)
                self.assertEqual(set(v.values()), {"?"})
        # Editing every target outcome leaves fitted rules and plans unchanged.
        b = "W0"
        ctx["stage"] = "freeze"
        for k in p.GROUPS[b]:
            ctx["ref"][k] = dict.fromkeys("drkmfp", 1.0)
        self.assertEqual(frozen[b], p.execute(ctx, b, team)[0])

    def test_metrics(self):
        for x in ([3, 4, 5], [0, 1, 2, 3], [1] * 7, [0, 1, 1, 1]):
            r = p.half(dict(enumerate(x)))
            self.assertAlmostEqual(sum(r.values()), len(x) / 2)
            self.assertEqual(len(set((v, r[i]) for i, v in enumerate(x))), len(set(x)))
        weights = {i: 1 / (2 if i < 2 else 5) for i in range(7)}
        self.assertEqual(
            p.half({i: int(i < 2) for i in weights}, weights),
            {i: int(i < 2) for i in weights},
        )
        self.assertEqual(p.blend({"ok": 1}, {"ok": 0}, -1), {"ok": 1})
        self.assertEqual(p.blend({"ok": 1}, {"ok": 0}, 0.25), {"ok": 0.75})
        with self.assertRaises(ValueError):
            p.validate(dict(ok=0, bad=0, risk=1, wrisk=0, score=0), "TF")
        with self.assertRaises(ValueError):
            p.execute(
                {"size": "9", "stage": "reference"},
                ["PF01", 0],
                Pair(small=Script(), large=Script()),
            )

    def test_tag(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            stages.compact(
                root,
                dict(ver="a" * 16, batch="b" * 32, size="9", n=1),
                "reference",
                {"reference": dict(calls=4)},
                [],
            )
            data = (root / "LATEST.txt").read_bytes()
            stages.check_text(data, "a" * 16)
            with self.assertRaises(ValueError):
                stages.check_text(data.replace(b"calls=4", b"calls=8"), "a" * 16)

    def test_pins(self):
        for s in backend.SIZES:
            m = backend.spec(s)
            self.assertEqual(len(m["revision"]), 40)
            self.assertTrue(any(k.endswith(".safetensors") for k in m["files"]))
