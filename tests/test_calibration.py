import json
import unittest

from tests.test_panel import arm
from vs.rollout import Team
from vs.sim import Lab, LabModel


def roots():
    base = arm()
    trial = arm(0.12)

    def record(parent, intervention):
        forks = {
            h: [base, arm(0.06) if intervention == "AA" else trial if h >= 4 else base]
            for h in (1, 2, 4, 8, 16, 32)
        }
        return {
            "parent": parent,
            "arm": intervention,
            "forks": forks,
            "static": {"old": base, "new": base},
        }

    return [
        {
            "seed": s,
            "steps": [[0, 1], [2, 3]] * 64,
            "panels": {i: base for i in (0, 8, 16, 32, 64, 128)},
            "trials": [record(p, a) for p in (0, 16, 32) for a in ("AA", "U")],
            "noise": [0.001],
        }
        for s in (101, 102, 103)
    ]


class TestCalibration(unittest.TestCase):
    def test_window(self):
        from vs.calibration import window

        steps = [[[i % 4] for i in range(32)] for _ in range(3)]
        result = window(steps, range(4), range(8))
        self.assertEqual(result["B"], 4)
        self.assertEqual(result["windows"]["4"]["all_coverage"], 0.5)
        self.assertIsNone(window([[[0]] * 16] * 3, range(4))["B"])
        self.assertIsNone(window([[[0]] * 16] * 3, [0])["B"])

    def test_lock(self):
        from vs.calibration import lock

        report = lock(json.loads(json.dumps(roots())), range(4), p_budget=4 * 256)
        self.assertTrue(report["ready"])
        self.assertEqual((report["N"], report["h"], report["default"]), (64, 4, "Step"))
        self.assertLessEqual(report["A"], 4)
        self.assertEqual(report["W"] % report["B"], 0)
        self.assertEqual(report["L"], max(report["B"], 4))
        self.assertGreaterEqual(report["threshold"], 0.06 - 1e-12)
        self.assertEqual(report["noise"], 0.001)
        self.assertGreater(report["calibration"]["synthetic"]["max_abs"], 0)
        self.assertEqual(report["calibration"]["step"]["blocks"], 3)
        self.assertTrue(report["calibration"]["step"]["exploratory"])
        json.dumps(report, allow_nan=False)

    def test_no_informative_comparisons_and_no_aa(self):
        from vs.calibration import lock

        rr = roots()
        for r in rr:
            r["trials"] = [t for t in r["trials"] if t["arm"] == "AA"]
        report = lock(rr, range(4))
        self.assertEqual(report["default"], "Static")
        self.assertIn(report["h"], (1, 2, 4, 8, 16))
        for r in rr:
            r["trials"] = r["trials"][:1]
        report = lock(rr, range(4))
        self.assertFalse(report["ready"])
        self.assertIsNone(report["threshold"])
        self.assertFalse(lock(roots(), range(4), p_budget=100)["ready"])

    def test_no_platform_when_effects_or_noise_large(self):
        from vs.calibration import lock

        for change in (lambda b, i, j: 0.3 if b else -0.3, 0.05):
            rr = roots()
            for root in rr:
                for step in (16, 64):
                    root["panels"][step] = arm(change)
            self.assertEqual(lock(rr, range(4))["N"], 128)
        rr[0]["seed"] = rr[1]["seed"]
        with self.assertRaises(ValueError):
            lock(rr, range(4))

    def test_proxy_noise_is_same_input(self):
        from vs.calibration import proxy_noise

        out = proxy_noise(
            Team(LabModel(), Lab), list("abcd"), "first", 12, lambda: None
        )
        self.assertEqual((out["hits"], out["q_exec"], out["noise"]), (24, 192, 0))

    def test_trial_cost_and_leave_one_root_out(self):
        from vs.calibration import lock

        rr = roots()
        for root in rr:
            for t in root["trials"]:
                t["costs"] = {0: 0, 1: 1, 2: 2, 4: 6, 8: 5, 16: 9}
        result = lock(rr, range(4))
        self.assertEqual(result["h"], 8)
        self.assertEqual(len(result["selection"]["folds"]), 3)
        for fold in result["selection"]["folds"]:
            self.assertEqual(fold["h"], 8)
            self.assertEqual(fold["heldout"]["8"]["wrong"], 0)
        for root in rr:
            for t in root["trials"]:
                if t["arm"] == "U":
                    t["forks"][32] = [arm(), arm(0.12, WH=0.8)]
        result = lock(rr, range(4))
        self.assertEqual(result["default"], "Static")
        self.assertGreater(result["selection"]["methods"]["8"]["unsafe"], 0)

    def test_heldout_null_stream_is_independent(self):
        from vs.calibration import lock

        rr = roots()
        for root in rr:
            root["validation"] = [
                {
                    "parent": i,
                    "arm": "AA",
                    "forks": {4: [arm(seed=i + 300), arm(0.25, seed=i + 300)]},
                }
                for i in (0, 2, 16)
            ]
        out = lock(rr, range(4))
        self.assertLess(out["threshold"], 0.25)
        self.assertEqual(out["validation"]["step"]["opportunities"], 6)
        self.assertEqual(out["validation"]["step"]["roots_passing"], 3)
        rr[0]["validation"] = [rr[0]["trials"][0]]
        with self.assertRaises(ValueError):
            lock(rr, range(4))

    def test_budget(self):
        from vs.calibration import budget

        b = budget(32, 3, 4, first=18, rollback=4)
        self.assertEqual((b["L"], b["W"], b["attempts"]), (4, 6, 2))
        self.assertEqual(b["training"], 192 * (32 + 2 * 2 * 4 + 4))
        self.assertEqual(b["Q"], 2048)
        self.assertEqual(b["static_training"], 192 * 36)
        self.assertRaises(ValueError, budget, 32, 0, 4)
        self.assertRaises(ValueError, budget, 32, 3, 4, rollback=-1)

    def test_survey(self):
        from vs.calibration import survey

        class Guard(Team):
            def prefix(self, key, *args, **kwargs):
                assert kwargs["native"] == key.startswith("p")
                if key == "t0":
                    return {"C": 0}
                return super().prefix(key, *args, **kwargs)

        tasks = {
            "P": [f"p{i}" for i in range(4)],
            "T": [f"t{i}" for i in range(4)],
            "families": {f"t{i}": str(i) for i in range(4)},
        }
        result = survey(Guard(LabModel(), Lab), tasks, "first", 13, lambda: None)
        self.assertTrue(result["ready"])
        self.assertEqual(result["reachable"], ["1", "2", "3"])
        self.assertEqual(result["all_families"], ["0", "1", "2", "3"])
        self.assertEqual(result["t_requests"], 16)
        self.assertEqual(result["p_requests"], 16)
        self.assertEqual(result["p_exec"], 768)

        class Early(Guard):
            def prefix(self, key, *args, **kwargs):
                out = super().prefix(key, *args, **kwargs)
                if key.startswith("p"):
                    out["events"] = [
                        {
                            "type": "tool",
                            "role": "clerk",
                            "tool": "send",
                            "args": {},
                            "output": "OK",
                        }
                    ]
                return out

        result = survey(Early(LabModel(), Lab), tasks, "first", 13, lambda: None)
        self.assertFalse(result["ready"])
        self.assertEqual(result["reason"], "pre_handoff_harm")
        self.assertEqual(result["pre_harm_rate"], 1)
