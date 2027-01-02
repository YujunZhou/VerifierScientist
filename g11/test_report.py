"""数值合成表。检查处处配对、等权和匿名，无模型或评分包。"""

from copy import deepcopy
import json
import random
import unittest

from . import report as r
from . import protocol as p


def metric(result=0, score=None, risk=0, wrisk=0):
    ok = int(result == 1)
    return dict(
        ok=ok,
        bad=int(result == 2),
        risk=risk,
        wrisk=wrisk,
        score=ok if score is None else score,
    )


def row(i=0, group=0, wave=3, src="W", **values):
    arms = {a: metric(values.get(a, 0)) for a in p.ACTIONS}
    probs = {a: 0 for a in p.CHOICES}
    probs.update(coin=0.5, matched=0.25, sel_rev=-1)
    arms.update({a: p.blend(arms["D"], arms["R"], prob) for a, prob in probs.items()})
    return dict(
        src=src,
        case="secret-case-" + str(i),
        family="secret-flow-" + str(group),
        stream=wave,
        arms=arms,
        choices=probs,
    )


class ReportTest(unittest.TestCase):
    def test_family_weights_directions_and_selection(self):
        data = [row(0, 0, D=1), row(1, 1, R=1), row(2, 1, R=1), row(3, 1, R=1)]
        before = deepcopy(data)
        x = json.loads(r.detail("W", data))
        self.assertEqual(
            (x["n"], x["cases"], x["families"], x["waves"]), (4, 4, 2, [3])
        )
        self.assertEqual(x["arms"]["D"]["ok"], 0.5)
        self.assertEqual(x["arms"]["R"]["ok"], 0.5)
        self.assertEqual(x["best"], "D")
        self.assertIn("R", x["ties"])
        self.assertEqual(len(x["controls"]), 45)
        self.assertEqual(set(x["arms"]), set(p.METHODS))
        self.assertEqual(len(r.PROPOSALS), 10)
        for name in r.PROPOSALS:
            self.assertNotIn(name, x["controls"])
            self.assertEqual(set(x["pairs"][name]), set(p.METHODS))
        self.assertEqual(set(x["pairs"]["sel_rev"]), set(p.METHODS))
        for pairs in x["pairs"].values():
            self.assertTrue({"D", "R", "draw", x["best"]} <= set(pairs))
        paired = x["pairs"]["R"]["D"]
        self.assertEqual(paired["signs"], [1, 0, 1])
        self.assertEqual(paired["leave_one_out"], [-1, 1])
        self.assertEqual(paired["se"], 1)
        self.assertEqual(paired["raw"], [0, 3, 0, 1, 0, 0, 0, 0, 0])
        self.assertEqual((paired["gain"], paired["loss"]), (0.5, 0.5))
        self.assertEqual(x, json.loads(r.detail("W", data[::-1])))
        self.assertEqual(data, before)

    def test_matrix_unknown_and_fractional_expectations(self):
        rows = [row(i, D=i // 3, R=i % 3) for i in range(9)]
        x = json.loads(r.detail("W", rows))
        pair = x["pairs"]["R"]["D"]
        self.assertEqual(pair["raw"], [1] * 9)
        self.assertAlmostEqual(pair["known"], 4 / 9)
        self.assertAlmostEqual(pair["unknown_bounds"][0], -1 / 3)
        self.assertAlmostEqual(pair["unknown_bounds"][1], 1 / 3)
        self.assertIsNone(pair["se"])
        self.assertIsNone(pair["leave_one_out"])
        self.assertNotIn("risk", x["arms"]["R"])
        self.assertEqual(x["arms"]["coin"]["pR"], 0.5)
        self.assertEqual(x["arms"]["sel_rev"]["fallback"], 1)
        self.assertEqual(x["arms"]["sel_rev"]["pR"], 0)
        self.assertEqual(x["pairs"]["sel_rev"]["D"]["same"], 1)
        self.assertAlmostEqual(x["pairs"]["matched"]["D"]["gain"], 0.25 / 9)
        self.assertAlmostEqual(x["pairs"]["coin"]["D"]["loss"], 0.5 / 9)
        self.assertAlmostEqual(x["pairs"]["coin"]["D"]["success_to_unknown"], 0.5 / 9)

    def test_combined_waves_and_partial_or_duplicate_rejection(self):
        rows = [row(0, wave=3, D=1), row(0, wave=4, R=1)]
        self.assertIn("waves=4 ", r.render("W", rows[1:]))
        x = json.loads(r.detail("W", rows))
        self.assertEqual((x["families"], x["n"], x["cases"]), (1, 2, 1))
        pair = x["pairs"]["R"]["D"]
        self.assertEqual(pair["signs"], [0, 1, 0])
        self.assertEqual(pair["by_wave"], {"3": -1, "4": 1})
        for broken in (rows + [row(1)], rows + [row(0)], [row(), row(0, 1, 4)], []):
            with self.assertRaises(ValueError):
                r.render("W", broken)

    def test_controls_risk_and_no_identifiers(self):
        data = [
            row(0, src="PF", gen_contrast=1, x_transfer=1, R=1),
            row(1, src="PF", gen_contrast=1, x_transfer=1),
        ]
        data[1]["arms"]["R"] = dict(metric(0, 0.75, 1, 1), text="private-instructions")
        text = r.render("PF", data)
        detail = r.detail("PF", data)
        for s in (text, detail):
            self.assertNotIn("secret-", s)
            self.assertNotIn("private-instructions", s)
        x = json.loads(detail)
        self.assertEqual(x["best"], "R")
        self.assertEqual(x["arms"]["R"]["score"], 0.875)
        self.assertEqual(x["arms"]["R"]["risk"], 0.5)
        self.assertEqual(x["pairs"]["gen_contrast"]["R"]["differences"]["wrisk"], -0.5)
        self.assertIn("R 500 0 500 0 0 0/0 875 500/500", text)

    def test_new_coverage_vs_redraw_and_unknown(self):
        data = [
            row(0, gen_minimal=1),
            row(1, draw=1, gen_minimal=1),
            row(2, D=1),
            row(3, D=1, gen_minimal=2),
            row(4, D=2, gen_minimal=1),
        ]
        x = json.loads(r.detail("W", data))
        cov = x["coverage"]
        self.assertAlmostEqual(cov["fixed"]["methods"]["gen_minimal"]["new"], 0.4)
        m = cov["fixed_draw"]["methods"]["gen_minimal"]
        self.assertEqual(
            m,
            dict(
                new=0.2, lost=0.2, retained=0.2, lost_to_unknown=0.2, from_unknown=0.2
            ),
        )

    def test_ascii_order_and_budget_all_sources(self):
        rng = random.Random(71)
        for src in p.SOURCES:
            data = [row(i, i % 4, src=src) for i in range(40)]
            for sample in data:
                for name in p.ACTIONS:
                    out = rng.randint(0, 2)
                    risk = int(src in r.RISK and not out)
                    sample["arms"][name] = metric(out, rng.random(), risk, risk)
                for name in p.CHOICES:
                    prob = rng.choice((-1, 0, 0.5, 1))
                    sample["choices"][name] = prob
                    sample["arms"][name] = p.blend(
                        sample["arms"]["D"], sample["arms"]["R"], prob
                    )
            text = r.render(src, data)
            self.assertTrue(text.isascii())
            self.assertLessEqual(len(text), 2800)
            self.assertEqual(
                tuple(x.split()[0] for x in text.splitlines()[2:]), r.METHODS
            )
            self.assertEqual("risk/w" in text, src in r.RISK)
            self.assertEqual(" C " in text, len(src) == 2)

    def test_bad_fields(self):
        for op in (
            lambda x: x.update(src="TF"),
            lambda x: x.update(stream=5),
            lambda x: x["arms"].pop("x_direct"),
            lambda x: x["choices"].pop("coin"),
            lambda x: x["choices"].update(matched=-0.01),
            lambda x: x["arms"]["draw"].update(bad=float("nan")),
            lambda x: x["arms"]["K"].update(ok=1, bad=1),
            lambda x: x["arms"]["gen_initial"].update(risk=1),
        ):
            item = row()
            op(item)
            with self.assertRaises(ValueError):
                r.render("W", [item])


if __name__ == "__main__":
    unittest.main()
