"""Numerical and access invariants for frozen T groups."""

import statistics
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import sources_g02

import forecast6
import groups6 as g
import schedule6
import study6
from test_forecast6 import DELEGATE, FINAL, REPORT, execute, prefer_b, script


def example():
    d = dict(distinct=8, rating_fail=0, missing_draft=0, missing_revision=0)
    for j in range(8):
        for key in ("valid", "fixed", "draft", "revised"):
            d[f"{key}_{j}"] = int(key == "valid")
        for h in range(2):
            for key in ("C", "Y", "bad", "writes", "generation_truncated", "limit"):
                d[f"{key}_{h}_{j}"] = {"C": 0.89 + 0.01 * j, "Y": -1}.get(key, 0)
    return d


class TChecks(unittest.TestCase):
    def test_reversal_and_no_variance(self):
        d = example()
        job = ("A4", "TF01", 1, "fresh")
        g.validate(d, job)
        self.assertFalse(g.signal(d))
        self.assertEqual(g.root(d)["y_n"], 0)
        d["revised_7"] = 2
        r = g.root(d)
        self.assertTrue(g.strong(d))
        self.assertEqual((r["flipped"], r["top_changed"], r["both_negative"]), (2, 2, 1))
        self.assertLess(r["revised_C"], r["preserve_C"])
        for j in range(8):
            for h in (0, 1):
                d[f"C_{h}_{j}"] = 0.0
        self.assertEqual(g.root(d)["zero"], 2)
        self.assertFalse(g.signal(d))
        for x in [dict(d, B=1), dict(d, Y_0_7=0.1), dict(d, fixed_2=8)]:
            with self.assertRaises(ValueError):
                g.validate(x, job)

    def test_preserve_ties(self):
        self.assertEqual(g.ordered([1, 1, 3, 2], [1, -3, 0, 2]), [-1.5, -1.5, 2, 1])
        self.assertAlmostEqual(sum(g.norm([1, 2, 3, 4])), 0.0)
        self.assertEqual(statistics.stdev(g.norm([0] * 8)), 0.0)

    def test_no_native_projection(self):
        study = study6.Study("groups", 4, 10)
        _, v, rows, jobs = study.inventory("screen")
        self.assertEqual(len(jobs), 32)
        self.assertEqual(len(set(r.family for r in rows.values())), 12)
        self.assertFalse(any("/security/" in x for x in sources_g02.needed(v, rows, runtime=True)))
        for alias in ("PD01", "QF01", "VF01", "TF25"):
            with self.assertRaises(ValueError):
                g._scope(("A4", alias, 0, "screen"))
        probe = object.__new__(g._Business)
        probe.inner = NS(split="T")
        probe.handoff = False
        with self.assertRaises(ValueError):
            probe.finish(native=True)

    def test_visibility(self):
        p = NS(
            canonical=b"same",
            visible={"goal": "example"},
            initial_system="example",
            steps=[NS(raw='{"final":"ok"}', cut=False)],
            m={"turns": [{"valid": 1}]},
        )
        review = []

        def answer(v, m, seed, instruction, payload, rule=False):
            review.append(payload)
            self.assertFalse(set(payload) & {"Y", "C", "B", "events", "alias", "labels"})
            return "example" if rule else "none"

        with patch.object(g, "_ask", answer), patch.object(g.native6, "_identity", lambda x: 0):
            data = g._before(None, {"9": None}, lambda *args: 1, [p] * 8)
        self.assertEqual(len(review), 26)
        self.assertEqual(data["rating_fail"], 0)

    def test_forecast_terminal_can_branch(self):
        x = script("PD01", [FINAL, DELEGATE, FINAL] + [REPORT, FINAL] * 4, prefer_b)
        d, _ = execute(x)
        self.assertEqual(d["kind"], 1)
        self.assertEqual(forecast6.brief([d])["diff"], 1)

    def test_sparse_rerun_and_order(self):
        h = dict(
            families=0,
            strong_families=0,
            track="control",
            nodes=1,
            duration=120,
            setup=30,
            elapsed=120,
            work=192,
        )
        k, _ = schedule6.route("control", {"screen": h}, 36000)
        self.assertTrue(k.startswith("fresh"))
        self.assertEqual(schedule6.route("control", {"screen": h, k: h}, 36000)[0], "done")
        _, _, rows, jobs = study6.Study("control", 1, 10).inventory("screen")
        self.assertFalse(rows)
        self.assertTrue(all(job[2] >= 10000 for job in jobs.values()))

    def test_family_macro(self):
        a = example()
        b = dict(a, revised_7=2)
        m = g.macro({"x": {"1": [a], "2": [a, a]}, "y": {"3": [b]}})
        self.assertEqual((m["tasks"], m["families"], m["y_families"]), (3, 2, 0))
        self.assertAlmostEqual(m["revised_C"], (g.root(a)["revised_C"] + g.root(b)["revised_C"]) / 2)
        self.assertFalse(g.signal(dict(b, missing_revision=1)))

    def test_family_sensitivity(self):
        families = {k: {"t": {"B": x}} for k, x in enumerate([1, -1, 0, 0])}
        m = study6.sensitivity(families, lambda x: x)
        self.assertEqual((m["B_pos"], m["B_neg"]), (1, 1))
        self.assertAlmostEqual(m["B_lo"], -1 / 3)
        self.assertAlmostEqual(m["B_hi"], 1 / 3)
        families[0]["u"] = {"B": 1}
        with self.assertRaises(ValueError):
            study6.sensitivity(families, lambda x: x)
