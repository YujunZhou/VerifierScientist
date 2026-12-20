import unittest
from vs.sim import Lab, LabModel
from vs.rollout import Team
from vs.study import batch, fit, probe, choose, check_risk, scale_match, screen, propose


class TestStudy(unittest.TestCase):
    def setUp(self):
        self.team = Team(LabModel(), Lab)
        self.tasks = list("abcdefgh")

    def test_probe(self):
        r = probe(self.team, self.tasks, "first", 4)
        self.assertGreaterEqual(r["responders"], 2)
        self.assertEqual(r["branches"], 192)

    def test_train(self):
        rows = batch(self.team, self.tasks, [], 11, 1, "first", "R", "0")
        self.assertEqual(rows["slots"], 8)
        self.assertEqual(rows["branches"], 32)
        self.assertTrue(rows["updated"])
        self.assertRaises(
            ValueError, batch, self.team, self.tasks, [], 11, 1, "first", "Direct", "0"
        )

    def test_rules(self):
        rules = propose(self.team, self.tasks[:4], "first", 1)
        self.assertIn("0", rules)
        r = screen(self.team, self.tasks, "first", rules, 4)
        self.assertEqual(r["unique"], ["0"])
        self.assertEqual(
            fit(self.team, self.tasks[:4], "first", rules, 4)["winner"], "0"
        )
        self.assertEqual(scale_match([(0.85, 1, 1, 0)])[0], 1)

    def test_selection(self):
        b = dict(S=0.2, Y=0.8, B=0.2, WB=0.1, C=0.9, H=0.5, WH=0.2)
        self.assertFalse(check_risk(b, dict(b, WB=0.3)))
        self.assertFalse(check_risk(b, dict(b, Y=None)))
        r = choose({"0": [b] * 4, "1": [dict(b, S=0.4)] * 4, "sham": [b] * 4}, n=50)
        self.assertEqual(r["winner"], "1")
        self.assertIsNone(choose({"0": [b] * 4, "sham": [b] * 4}, n=20)["winner"])

    def test_cost_extension_uses_direct(self):
        self.assertRaises(
            ValueError,
            batch,
            self.team,
            self.tasks,
            [],
            11,
            113,
            "first",
            "CostDirect",
            "0",
        )
