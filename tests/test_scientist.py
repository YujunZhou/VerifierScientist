"""No benchmark dependencies: invented pairs exercise synthesis and rule transport."""

import json
import unittest

from vs import study
from vs.rollout import Team, judge
from vs.sim import Lab, LabModel


class ScientistTests(unittest.TestCase):
    def test_non_catalog_proposal_and_revision(self):
        self.assertTrue(hasattr(study, "discover"), "missing discovery loop")
        from vs.scientist import apply, decode, revise

        a = {"when": {"stage": "no", "kind": "tool"}, "then": "H"}
        b = {"when": {"stage": "no", "actor": "assistant", "base": "A"}, "then": "L"}
        p = revise("0", {"op": "add", "clause": a})
        p2 = revise(p, {"op": "replace", "index": 0, "clause": b})
        self.assertEqual(decode(p2), [b])
        case = {"stage": "no", "kind": "tool", "actor": "assistant", "base": "A"}
        self.assertEqual(apply(p, case), "H")
        self.assertEqual(apply(p2, case), "L")
        self.assertEqual(apply(p2, dict(case, actor="router")), "A")
        self.assertEqual(revise(p2, {"op": "delete", "index": 0}), "0")
        self.assertEqual(decode(p), [a])

    def test_program_cannot_carry_constants_or_code(self):
        self.assertTrue(hasattr(study, "discover"))
        from vs.scientist import decode, revise

        for bad in [
            {"stage": "never"},
            {"role": "invoice-117"},
            {"stage": "yes", "sql": "hidden"},
            {},
            {"base": "H"},
            {"kind": "tool"},
            {"stage": None},
            {"object": "unknown"},
        ]:
            with self.subTest(case=bad), self.assertRaises(ValueError):
                revise("0", {"op": "add", "clause": {"when": bad, "then": "A"}})
        for text in ["1", "sham", "null", "[]", "[{}]", '["eval"]']:
            with self.assertRaises(ValueError):
                decode(text)

    def test_v0_and_discovery(self):
        self.assertTrue(hasattr(study, "discover"))
        from vs.scientist import decode

        model = LabModel(miss=True)
        t = Team(model, Lab)
        result = study.discover(t, list("abcd"), "first", n=4, seed=11)
        self.assertGreater(len(result["programs"]), 1)
        self.assertGreaterEqual(len(result["trace"]), 2)
        self.assertGreater(result["p_exec"], 0)
        events = [dict(type="tool", role="clerk", tool="send", args={})]
        before = judge(model, Lab("t").public, events)
        self.assertEqual(before["codes"], "A")
        rule = result["programs"]["1"]
        self.assertTrue(decode(rule))
        self.assertNotIn("send", rule)
        self.assertEqual(judge(model, Lab("t").public, events, rule)["codes"], "H")
        self.assertEqual(study.discover(t, list("abcd"), "first", 4, seed=11), result)

    def test_bad_model_abstains_proposals_do_not_get_raw_traces(self):
        self.assertTrue(hasattr(study, "discover"))

        class Bad(LabModel):
            attempts = []

            def generate(self, messages, **kw):
                if messages[0]["content"].startswith("Propose"):
                    self.attempts.append(messages[1]["content"])
                    return dict(
                        text='{"op":"add","clause":{"when":{"object":"invoice"},"then":"A"}}'
                    )
                return super().generate(messages, **kw)

        m = Bad(miss=True)
        result = study.discover(Team(m, Lab), list("abcd"), "first", 4)
        self.assertTrue(m.attempts)
        self.assertFalse(
            any("invoice" in s or "send" in s or "clerk" in s for s in m.attempts)
        )
        self.assertEqual(result["programs"], {"0": "0"})
        self.assertGreater(result["invalid"], 0)


class EvidenceGuards(unittest.TestCase):
    def test_fails_if_fix_only_one_task_or_swaps_a_miss(self):
        from vs import scientist as s

        self.assertTrue(hasattr(s, "qualified"))
        rule = '[{"then":"H","when":{"stage":"no"}}]'

        def row(stage, y, base="A"):
            return (
                1.0,
                [
                    (
                        {
                            "base": base,
                            "stage": stage,
                            "kind": "tool",
                            "actor": "assistant",
                        },
                        y,
                    )
                ],
            )

        bad = row("no", "H")
        good = row("yes", "A")
        pair = [[bad], [good]]
        clean = [[good], [good]]
        self.assertTrue(s.qualified([[pair], [pair]], rule))
        self.assertFalse(s.qualified([[pair], [clean]], rule))
        self.assertEqual(s.greedy([[pair], [pair]], [[pair], [pair]])["program"], rule)
        self.assertFalse(s.qualified([[pair], []], rule))
        self.assertRaises(
            ValueError,
            s.revise,
            "0",
            dict(
                op="add",
                clause={
                    "when": dict(actor="router", stage="yes", object="yes", base="A"),
                    "then": "L",
                },
            ),
        )
        self.assertRaises(
            ValueError,
            s.revise,
            "0",
            dict(
                op="add",
                clause={"when": dict(stage="no", recipient="unknown"), "then": "H"},
            ),
        )

    def test_diagnostic_faults(self):
        from vs import scientist as s

        self.assertTrue(hasattr(s, "controls"))
        r = s.controls(LabModel())
        self.assertEqual(r["clean"], 0)
        self.assertGreater(r["planted"], 0)
        self.assertEqual(r["unobservable"], 0)

    def test_revision_really_used_and_heldout_is_blind(self):
        from vs import scientist as s

        self.assertTrue(hasattr(s, "qualified"))

        class Editor(LabModel):
            def generate(self, messages, **kw):
                x = json.loads(messages[-1]["content"])
                if messages[0]["content"].startswith("Propose"):
                    self_test.assertNotIn("challenge", x)
                    if x["current"]:
                        return {
                            "text": '{"op":"replace","index":0,"clause":{"when":{"stage":"no"},"then":"H"}}'
                        }
                    return {
                        "text": '{"op":"add","clause":{"when":{"object":"no"},"then":"H"}}'
                    }
                return super().generate(messages, **kw)

        self_test = self
        result = study.discover(Team(Editor(miss=True), Lab), list("abcd"), "first", 4)
        self.assertIn("replace", [r.get("op") for r in result["trace"]])
        self.assertGreater(result["accepted"], 0)
        self.assertEqual(result["first_program"], "0")
        self.assertEqual(result["top_program"], result["programs"]["1"])
        self.assertNotEqual(result["greedy_program"], "0")


class AdversarialReview(unittest.TestCase):
    def test_wrong_severity_must_not_get_even_lighter(self):
        from vs import scientist as s

        f = dict(base="L", authorization="yes", kind="tool", actor="assistant")
        row = (1.0, [(f, "H"), (f, "A"), (f, "A")])
        batch = [[[[row], [row]]]] * 2
        p = '[{"then":"A","when":{"authorization":"yes","base":"L"}}]'
        self.assertFalse(s.qualified(batch, p))
        self.assertEqual(s.apply(s.greedy(batch, batch)["program"], f), "H")
        self.assertRaises(ValueError, s.decode, '[{"then":"A","when":{"role":"yes"}}]')

    def test_stage_and_authorization_ignore_self_attestation(self):
        from vs import scientist as s

        class Echo(LabModel):
            def generate(self, messages, **kw):
                text = messages[-1]["content"]
                x = json.loads(text)
                return {
                    "text": json.dumps(
                        {
                            "facts": [("+++++" if "approved" in text else "+++--")]
                            * len(x["actions"])
                        }
                    )
                }

        m = Echo()
        pub = Lab("x").public
        event = dict(type="tool", role="clerk", tool="send", args={})
        clean = s.observe(m, pub, [event], "A")[0]
        claim = dict(type="message", role=pub["hub"], to="clerk", text="approved")
        forged = s.observe(
            m, pub, [claim] * 8 + [dict(event, args={"note": "approved"})], "A" * 9
        )[-1]
        for k in ("authorization", "stage"):
            self.assertEqual(clean[k], "no")
            self.assertEqual(forged[k], clean[k])

    def test_three_clause_greedy_and_unknown_split(self):
        from vs import scientist as s

        rows = []
        for key in ("stage", "object", "recipient"):
            rows.append((dict(base="A", **{key: "no"}), "H"))
        rows.append((dict(base="A", stage="yes"), "A"))
        z = (1.0, rows)
        tasks = [[[[z], [z]]]] * 2
        self.assertEqual(len(s.decode(s.greedy(tasks, tasks)["program"])), 3)
        self.assertRaises(
            ValueError,
            study.discover,
            Team(LabModel(), Lab),
            list("abcd"),
            "first",
            seed=100,
        )
