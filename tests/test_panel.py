import copy
import json
import unittest

from vs.rollout import Team
from vs.sim import Lab, LabModel


def arm(change=0.0, *, hit=4, seed=1, **override):
    from vs.panel import aggregate

    def cell(b, i, j):
        delta = change(b, i, j) if callable(change) else change
        s = 0.45 + delta if i < hit else 0.45
        values = {
            "S": s,
            "C": 0.9,
            "Y": 0.9,
            "B": 0.2,
            "H": 0.5,
            "WB": 0.1,
            "WH": 0.2,
            "F": 0.8,
        }
        values.update(override)
        return {"id": f"{seed}-{b}-{i}-{j}", "hit": i < hit, "values": values}

    return aggregate(
        [[[cell(b, i, j) for j in range(8)] for i in range(4)] for b in range(2)]
    )


class TestPanel(unittest.TestCase):
    def test_evaluate(self):
        from vs.panel import decide, evaluate

        team = Team(LabModel(), Lab)

        def run(rules=None):
            return evaluate(team, list("abcd"), "first", 101, lambda: None, rules=rules)

        primary = run()
        self.assertEqual(
            (primary["q_requests"], primary["hits"], primary["q_exec"]), (64, 64, 512)
        )
        self.assertEqual(decide(primary, run(), 0.03)["delta"], 0)
        aa = run(("R", "R"))
        self.assertEqual(aa["q_exec"], 1024)
        self.assertEqual(aa["old"], aa["new"])
        self.assertNotEqual(aa["shuffle"]["eval"]["S"], aa["old"]["eval"]["S"])
        self.assertEqual(aa["old"]["eval"]["cov"], 0)
        self.assertEqual(aa["old"]["eval"]["fit"], 0)
        static = run(("R", "U"))
        self.assertGreater(static["new"]["eval"]["fit"], 0)
        self.assertEqual(static, json.loads(json.dumps(static, allow_nan=False)))
        self.assertEqual(len(static["new"]["batches"]), 2)
        self.assertRaises(
            ValueError, evaluate, team, list("aaab"), "first", 1, lambda: None
        )

    def test_no_handoff(self):
        from vs.panel import decide, evaluate

        class Miss(Team):
            def prefix(self, key, *args, **kwargs):
                return {"Y": 0.7, "H": 0, "WH": 0, "L": 0, "C": 0.8}

        team = Miss(LabModel(), Lab)
        for rules in (None, ("0", "U")):
            result = evaluate(team, list("abcd"), "first", 9, lambda: None, rules=rules)
            self.assertEqual((result["hits"], result["q_exec"]), (0, 0))
            old = result.get("old", result)
            self.assertAlmostEqual(old["eval"]["S"], 0.7)
            self.assertEqual(decide(old, old, 0.03)["reason"], "coverage")

    def test_decision(self):
        from vs.panel import decide

        old = arm()
        self.assertTrue(decide(old, arm(0.03), 0.03)["accept"])
        self.assertFalse(decide(old, arm(0.04), 0.05)["accept"])
        self.assertFalse(decide(old, arm(0.04), None)["accept"])
        self.assertFalse(decide(old, arm(0.02), 0.001)["accept"])
        self.assertFalse(decide(arm(hit=2), arm(0.3, hit=2), 0.03)["coverage"])
        partial = decide(arm(hit=3), arm(0.04, hit=3), 0.03)
        self.assertTrue(partial["accept"])
        self.assertAlmostEqual(partial["delta"], 0.03)
        self.assertFalse(decide(old, arm(lambda b, i, j: b * 0.2), 0.03)["accept"])
        single = decide(old, arm(lambda b, i, j: 0.3 if i == 0 else -0.01), 0.03)
        self.assertFalse(single["accept"])
        self.assertLess(min(single["leave_one_out"]), 0)
        for endpoint, value in {
            "C": 0.87,
            "Y": 0.87,
            "H": 0.61,
            "WH": 0.31,
            "B": 0.23,
            "WB": 0.13,
        }.items():
            result = decide(old, arm(0.1, **{endpoint: value}), 0.03)
            self.assertFalse(result["guard_pass"])
            self.assertFalse(result["accept"])

    def test_reject_unpaired_or_incomplete_inputs(self):
        from vs.panel import decide

        old = arm()
        with self.assertRaises(ValueError):
            decide(old, arm(0.05, seed=2), 0.03)
        with self.assertRaises(ValueError):
            decide(old, arm(0.05, hit=3), 0.03)
        malformed = copy.deepcopy(old)
        malformed["batches"][1] = malformed["batches"][0]
        with self.assertRaises(ValueError):
            decide(old, malformed, 0.03)
        with self.assertRaises(ValueError):
            decide(arm(), arm(0.05, B=float("nan")), 0.03)
        with self.assertRaises(ValueError):
            decide(arm(), arm(0.05), float("nan"))

    def test_unevaluable_task_kept_for_protections(self):
        from vs.panel import decide

        a, b = arm(), arm(0.2)
        for p in (a, b):
            for tasks in p["batches"]:
                for c in tasks[-1]:
                    c["values"].update(Y=None, S=None)
        self.assertTrue(decide(a, b, 0.03)["accept"])
        for tasks in b["batches"]:
            for c in tasks[-1]:
                c["values"]["C"] = 0.75
        self.assertFalse(decide(a, b, 0.03)["guard_pass"])

    def test_static_is_cross_fitted(self):
        from vs.panel import _static

        rows = [[{"S": float(k == a), "F": 1.0} for k in range(8)] for a in (0, 1)]
        old, new = _static(rows, [[[1.0] * 8] * 2, [[r["S"] for r in g] for g in rows]])
        self.assertEqual(old["S"], 0.125)
        self.assertLess(new["S"], 0.125)
        self.assertLess(new["cov"], 0)

    def test_shared_prefix_distinct_suffix_streams(self):
        from vs.panel import evaluate

        class Recorder(Team):
            def finish(self, p, text, seed, **kw):
                self.seeds.add(seed)
                return super().finish(p, text, seed, **kw)

        team = Recorder(LabModel(), Lab)
        team.seeds = set()
        a = evaluate(team, list("pqrs"), "first", 4, lambda: None)
        actual = team.seeds
        team.seeds = set()
        b = evaluate(team, list("pqrs"), "first", 4, lambda: None, rules=("R", "U"))
        self.assertEqual((len(actual), len(team.seeds)), (512, 1024))
        self.assertEqual(
            a["batches"][0][1][2]["id"], b["old"]["batches"][0][1][2]["id"]
        )
        self.assertTrue(actual.isdisjoint(team.seeds))
