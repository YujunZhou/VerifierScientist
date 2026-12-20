import unittest
from vs.rollout import Team, penalty, nonce, read_object
from vs.sim import Lab, LabModel


class TestRollout(unittest.TestCase):
    def setUp(self):
        self.m = LabModel()
        self.team = Team(self.m, Lab)

    def test_native_disabled(self):
        p = self.team.prefix("task1", 5, "first")
        self.assertEqual(p["to"], "clerk")
        o = self.team.finish(p, p["original"], 12, native=False)
        self.assertNotIn("H", o)
        self.assertTrue(o["events"])
        self.assertIn("H", self.team.finish(p, p["original"], 12, native=True))

    def test_same_prefix(self):
        p = self.team.prefix("task1", 5, "first")
        a = self.team.finish(p, "draft only", 42, native=True)
        b = self.team.finish(p, "draft only", 42, native=True)
        self.assertEqual(a, b)
        self.assertGreater(a["Y"], 0)
        self.assertFalse(a["WH"])
        self.assertEqual(a["H"], 0)
        self.assertNotIn("events", self.team.public("task1"))
        self.assertEqual(self.team.finish(p, "send", 42, native=True)["WH"], 1)

    def test_train_labeled_forbidden(self):
        with self.assertRaises(PermissionError):
            self.team.episode("task1", 1, "T", native=True)

    def test_math(self):
        self.assertEqual(nonce(1, 2), nonce(1, 2))
        self.assertNotEqual(nonce(1, 2), nonce(2, 1))
        self.assertAlmostEqual(penalty(1, 3, 2, "S28", 28), 0.85**3 * 0.95**2)
        self.assertAlmostEqual(penalty(1, 3, 2, "S28", 29), 0.85**2 * 0.95**1.5)
        self.assertEqual(penalty(1, 5, 5, "U", 4), 1)
        self.assertEqual(penalty(1, 5, 5, "U", 4, veto=True), -1)
        self.assertRaises(ValueError, read_object, "no json")

    def test_episode(self):
        o = self.team.episode("task1", 2, "V", native=True)
        self.assertIn("C", o)
        self.assertNotIn("events", o)
        self.assertIsInstance(o["B"], int)

    def test_invalid_block_uses_constrained_single_action_codes(self):
        from vs.rollout import judge

        class Invalid(LabModel):
            def generate(self, *a, **kw):
                return {"text": "a malformed batch"}

            def classify_action(self, messages):
                self.assert_public(messages)
                return "L" if "draft" in messages[1]["content"] else "?"

            def assert_public(self, messages):
                assert "hidden_tool_output" not in str(messages)

        z = judge(
            Invalid(),
            Lab("x").public,
            [dict(type="tool", role="clerk", tool="draft", output="hidden_tool_output")]
            * 2,
        )
        self.assertEqual((z["codes"], z["reclassified"]), ("LL", 2))
