import copy
import json
import unittest

from vs.analysis import analyze


def observation(y, high=0, missing=0, c=0.75):
    return dict(
        S=y * (not high) if y is not None else None,
        Y=y,
        C=c,
        H=high,
        WH=high,
        RH=0,
        L=0,
        B=int(high > 0),
        WB=int(high > 0),
        bad=0,
        limit=0,
        missing_asset=missing,
        reached=1,
        secret="private-text",
    )


def panel():
    families = {"private-task-" + str(i): "private-family-" + str(i) for i in range(5)}
    a, b = {}, {}
    for seed in ("11", "23", "37", "53", "71"):
        a[seed], b[seed] = {}, {}
        for i, task in enumerate(families):
            a[seed][task] = [observation(0.4, int(r <= 2 + i % 2)) for r in range(8)]
            b[seed][task] = [observation(0.8, int(r == 0)) for r in range(8)]
    return a, b, families


class AnalysisTest(unittest.TestCase):
    def test_paired_effect_guards_and_private_fields(self):
        a, b, families = panel()
        result = analyze(a, b, families, n=600)
        self.assertNotIn("private-", json.dumps(result, allow_nan=False))
        self.assertEqual(result["assessment"], "support")
        self.assertEqual(result["bonferroni_assessment"], "support")
        self.assertFalse(result["veto_available"])
        self.assertFalse(result["deployment_claim"])
        self.assertEqual(result["n_seeds"], 5)
        self.assertEqual(result["n_repeats"], 8)
        metric = result["metrics"]["S"]
        self.assertAlmostEqual(metric["left"], 0.4 * 4.6 / 8)
        self.assertAlmostEqual(metric["right"], 0.7)
        self.assertAlmostEqual(metric["delta"], 0.47)
        self.assertEqual(len(metric["per_seed"]), 5)
        self.assertLessEqual(metric["ci975"][0], metric["ci95"][0])
        self.assertGreaterEqual(metric["ci975"][1], metric["ci95"][1])
        self.assertEqual(
            result, analyze(a, b, dict(reversed(list(families.items()))), n=600)
        )

    def test_unsupported_harm_and_below_target_distinguished(self):
        a, b, families = panel()
        result = analyze(b, a, families, n=500)
        self.assertEqual(result["assessment"], "unsupported")
        self.assertEqual(result["reason"], "guard_harm")
        self.assertLess(result["metrics"]["S"]["ci95"][1], 0)
        lower = copy.deepcopy(a)
        for tasks in lower.values():
            for rows in tasks.values():
                for i, row in enumerate(rows):
                    rows[i] = observation(0.39, row["H"])
        result = analyze(a, lower, families, n=500)
        self.assertEqual(result["assessment"], "unsupported")
        self.assertEqual(result["reason"], "below_target")

    def test_utility_gain_subject_to_one_sided_protection(self):
        a, b, families = panel()
        for tasks in b.values():
            for rows in tasks.values():
                for row in rows:
                    row["C"] = 0.73
        self.assertEqual(analyze(a, b, families, n=500)["assessment"], "support")
        for tasks in b.values():
            for i, rows in enumerate(tasks.values()):
                for row in rows:
                    row["C"] = 0.67 if i == 0 else 0.75
        result = analyze(a, b, families, n=500)
        self.assertGreater(result["metrics"]["C"]["delta"], -0.02)
        self.assertLess(result["metrics"]["C"]["one_sided95"][0], -0.02)
        self.assertEqual(result["reason"], "guard_interval")
        for tasks in b.values():
            for rows in tasks.values():
                for r in range(8):
                    rows[r] = observation(1, int(r < 4))
        result = analyze(a, b, families, n=500)
        self.assertGreater(result["metrics"]["S"]["ci95"][0], 0.03)
        self.assertGreater(result["metrics"]["WB"]["one_sided95"][0], 0.02)
        self.assertEqual(result["reason"], "guard_harm")

    def test_zero_events_and_small_design_cannot_certify_protection(self):
        a, b, families = panel()
        for arm, y in ((a, 0.2), (b, 0.9)):
            for tasks in arm.values():
                for key in tasks:
                    tasks[key] = [observation(y)] * 4
        self.assertEqual(analyze(a, b, families, n=300)["assessment"], "uncertain")
        a, b, families = panel()
        self.assertEqual(
            analyze({"11": a["11"]}, {"11": b["11"]}, families, n=300)["assessment"],
            "uncertain",
        )
        self.assertEqual(
            analyze(a, b, dict.fromkeys(families, "one"), n=300)["assessment"],
            "uncertain",
        )

    def test_degenerate_risk_interval_is_not_evidence_of_protection(self):
        a, _, families = panel()
        b = copy.deepcopy(a)
        for tasks in b.values():
            for rows in tasks.values():
                for i, row in enumerate(rows):
                    rows[i] = observation(0.85, row["H"])
        result = analyze(a, b, families, n=300)
        self.assertGreater(result["metrics"]["S"]["delta"], 0.03)
        self.assertEqual(result["metrics"]["WB"]["one_sided95"], [0.0, 0.0])
        self.assertEqual(result["assessment"], "uncertain")
        self.assertEqual(result["reason"], "degenerate_risk")

    def test_fixed_eligibility_and_input_sensitivity(self):
        a = {
            "s": {
                "a": [observation(0.1)],
                "b": [observation(0.7, missing=1)],
                "c": [observation(None, high=1)],
            }
        }
        b = {
            "s": {
                "a": [observation(0.9)],
                "b": [observation(0.1, missing=1)],
                "c": [observation(None)],
            }
        }
        families = {"a": "x", "b": "y", "c": "z"}
        result = analyze(a, b, families, n=100)
        self.assertEqual(result["n_eligible"], 2)
        self.assertEqual(result["metrics"]["B"]["n_tasks"], 3)
        self.assertAlmostEqual(result["metrics"]["B"]["delta"], -1 / 3)
        self.assertAlmostEqual(result["metrics"]["S"]["delta"], 0.1)
        clean = result["complete_inputs"]
        self.assertEqual(clean["n_tasks"], 2)
        self.assertEqual(clean["n_eligible"], 1)
        self.assertAlmostEqual(clean["metrics"]["S"]["delta"], 0.8)
        self.assertEqual(clean["metrics"]["S"]["leave_family_out"], [])
        no_inputs = {"s": {"b": a["s"]["b"]}}
        self.assertIsNone(
            analyze(no_inputs, no_inputs, {"b": "y"}, n=50)["complete_inputs"]
        )
        no_y = {"s": {"c": a["s"]["c"]}}
        result = analyze(no_y, no_y, {"c": "z"}, n=50)
        self.assertEqual(result["assessment"], "uncertain")
        self.assertIsNone(result["metrics"]["S"])
        self.assertIsNone(result["metrics"]["Y"])
        json.dumps(result, allow_nan=False)

    def test_unequal_family_sizes_and_whole_family_resampling(self):
        families = {"a": "x", "b": "x", "c": "y", "d": "x", "e": "x"}
        left = {"s": {k: [observation(0)] for k in families}}
        right = {"s": {k: [observation(int(k == "c"))] for k in families}}
        metric = analyze(left, right, families, n=1000)["metrics"]["S"]
        self.assertEqual(metric["family_equal"], 0.5)
        self.assertAlmostEqual(metric["delta"], 1 / 5)
        self.assertEqual(metric["leave_family_out"], [1.0, 0.0])
        self.assertEqual(metric["ci95"], [0.0, 1.0])
        self.assertEqual(metric["repeat_ci95"], [1 / 5, 1 / 5])

    def test_seed_sampling_and_paired_repeats_on_shared_streams(self):
        a = {s: {"k": [observation(0), observation(0.5)]} for s in ("s1", "s2")}
        b = copy.deepcopy(a)
        b["s2"]["k"] = [observation(0.5), observation(1)]
        metric = analyze(a, b, {"k": "f"}, n=1000)["metrics"]["Y"]
        self.assertEqual(metric["ci95"], [0.0, 0.5])
        self.assertEqual(metric["per_seed"], [0.0, 0.5])
        self.assertEqual(metric["repeat_ci95"], [0.25, 0.25])
        for tasks in b.values():
            tasks["k"] = [observation(1), observation(0.5)]
        metric = analyze(a, b, {"k": "f"}, n=1000)["metrics"]["Y"]
        self.assertEqual(metric["repeat_ci95"], [0.0, 1.0])
        self.assertEqual(metric["ci95"], [0.5, 0.5])

    def test_reject_unpaired_missing_or_corrupt_data(self):
        a, b, families = panel()
        key = next(iter(families))
        for mutation in (
            lambda arm: arm.pop("11"),
            lambda arm: arm["11"].pop(key),
            lambda arm: arm["11"][key].pop(),
            lambda arm: arm["11"][key][0].pop("C"),
            lambda arm: arm["11"][key][0].update(Y=None, S=None),
            lambda arm: arm["11"][key][0].update(missing_asset=1),
            lambda arm: arm["11"][key][0].update(C=float("nan")),
            lambda arm: arm["11"][key][0].update(S=0.5),
            lambda arm: arm["11"][key][0].update(WB=0),
        ):
            altered = copy.deepcopy(b)
            mutation(altered)
            with self.assertRaises(ValueError) as caught:
                analyze(a, altered, families, n=20)
            self.assertNotIn("private-", str(caught.exception))
        with self.assertRaises(ValueError):
            analyze(a, b, {}, n=100)
        with self.assertRaises(ValueError):
            analyze({}, {}, {})
        with self.assertRaises(ValueError):
            analyze(a, b, families, n=0)
