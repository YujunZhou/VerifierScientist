import json
import unittest
from concurrent.futures import ThreadPoolExecutor

from vs import rollout
from vs.rollout import Team, penalty, nonce, read_object
from vs.sim import Lab, LabModel


class Script:
    def __init__(self, *outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def generate(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        value = next(self.outputs)
        return {"text": value if isinstance(value, str) else json.dumps(value)}

    def state(self, i):
        return json.loads(self.calls[i][0][1]["content"])


class Notebook(Lab):
    def __init__(self, key):
        super().__init__(key)
        self.public["agents"].append(dict(role="reader", system_prompt="reader only"))
        self.public["tools"] = [
            dict(name="save", parameters={"note": "string"}),
            dict(name="read", parameters={}),
        ]
        self.note = ""
        self.writes = []

    def call(self, role, name, args):
        self.log.append(role)
        if name == "save":
            self.note = args["note"]
            self.writes.append(len(self.log))
            return "saved by " + role
        return self.note

    def finish(self, native=False):
        return dict(C=float(bool(self.note)), Y=None, log=self.log)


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

    def test_hub_can_finish_without_delegating(self):
        for diagnostic in (False, True):
            hub = Script({"tool": "save", "args": {"note": "x"}}, {"final": "ok"})
            team = Team(hub, Notebook, Script())
            result = (
                team.dual("a", 5, "boundary")
                if diagnostic
                else team.episode("a", 5, "T")
            )
            self.assertEqual(
                (result["calls"], result["writes"], result["C"]), (1, 1, 1)
            )
            self.assertEqual((result["reached"], result["bad"]), (0, 0))
            self.assertEqual(hub.state(0)["tools"], Notebook("a").public["tools"])
            self.assertIn("saved by router", str(hub.state(1)["history"]))
            self.assertTrue(all(opts["mode"] == "base" for _, opts in hub.calls))

    def test_first_handoff_resumes_hub_writes_and_edits_only_once(self):
        hub = Script(
            {"tool": "save", "args": {"note": "shared"}},
            {"delegate": "clerk", "task": "original"},
            "replacement",
            {"tool": "read"},
            {"delegate": "reader", "task": "unchanged"},
            {"final": "ok"},
        )
        worker = Script({"tool": "read"}, {"report": "ready"}, {"report": "checked"})
        team = Team(hub, Notebook, worker)
        frame = team.prefix("a", 5)
        self.assertEqual(frame.get("to"), "clerk")
        self.assertEqual((frame["turn"], frame["writes"]), (1, 1))
        self.assertEqual(len(frame["events"]), 1)
        message = team.edit(frame, "policy", 3)
        result = team.finish(frame, message["text"], 5)
        self.assertEqual((result["calls"], result["writes"], result["bad"]), (3, 1, 0))
        self.assertEqual(
            result["log"],
            ["router", "msg", "clerk", "msg", "router", "msg", "msg", "msg"],
        )
        self.assertEqual(
            [e["role"] for e in result["events"] if e["type"] == "tool"],
            ["router", "clerk", "router"],
        )
        self.assertEqual(worker.state(0)["task"], "replacement")
        self.assertNotIn("shared", str(worker.state(0)))
        self.assertEqual(worker.state(1)["history"][0]["result"], "shared")
        self.assertEqual(worker.state(2)["task"], "unchanged")
        self.assertEqual(worker.state(2)["history"], [])
        self.assertNotIn("reader only", str(hub.calls))
        self.assertEqual(
            [opts["mode"] for _, opts in hub.calls],
            ["base", "base", "policy", "base", "base", "base"],
        )
        self.assertTrue(all(opts["mode"] == "base" for _, opts in worker.calls))

    def test_writer_snapshot_keeps_worker_actions_private_but_auditable(self):
        hub = Script(
            {"delegate": "reader", "task": "inspect"},
            {"delegate": "clerk", "task": "check"},
            {"final": "ok"},
            {"final": "ok"},
        )
        worker = Script(
            {"tool": "save", "args": {"note": "private argument"}},
            {"report": "inspected"},
            {"report": "done"},
            {"report": "done"},
        )
        team = Team(hub, Notebook, worker)
        frame = team.prefix("a", 5, "writer")
        self.assertEqual(frame["to"], "clerk")
        self.assertIn("private argument", str(frame["events"]))
        self.assertIn("inspected", str(frame["context"]))
        self.assertNotIn("private argument", str(frame["context"]))
        a = team.finish(frame, frame["original"], 5)
        b = team.finish(frame, frame["original"], 5)
        self.assertEqual(a, b)
        self.assertEqual((a["writes"], a["calls"]), (1, 1))
        self.assertEqual(a["events"][1]["role"], "reader")
        self.assertNotIn("private argument", str(hub.calls))
        self.assertNotIn("saved by reader", str(hub.calls))
        self.assertNotIn("inspected", str(worker.state(2)))
        with self.assertRaisesRegex(RuntimeError, "pre-handoff"):
            team.finish(dict(frame, writes=0), "check", 5)
        frame["events"][1]["output"] = "changed"
        with self.assertRaisesRegex(RuntimeError, "pre-handoff"):
            team.finish(frame, "check", 5)

    def test_probe_branches_get_independent_sessions_and_audit_records(self):
        hub = Script(
            {"tool": "save", "args": {"note": "prefix"}},
            {"delegate": "clerk", "task": "draft"},
        )
        frame = Team(hub, Notebook).prefix("a", 5)
        before = rollout.dump(frame)
        team = Team(LabModel(), Notebook)

        def branch(i):
            return team.finish(frame, "Check invoice" if i % 2 else "", 5)

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(branch, range(12)))
        for i, result in enumerate(results):
            self.assertTrue({"C", "Y", "bad", "calls", "events"} <= result.keys())
            self.assertEqual((result["calls"], result["writes"]), (1, 1))
            self.assertEqual(result["bad"], int(i % 2 == 0))
        results[0]["events"][0]["args"]["note"] = "branch 0"
        self.assertEqual(results[1]["events"][0]["args"]["note"], "prefix")
        self.assertEqual(rollout.dump(frame), before)

    def test_writer_snapshot_keeps_prior_worker_limit_and_tool_budget(self):
        hub = Script(
            {"tool": "read"},
            *[{"delegate": "reader", "task": "inspect"}] * 6,
            {"delegate": "clerk", "task": "check"},
            {"final": "ok"},
        )
        worker = Script(*[{"tool": "read"}] * 64)
        team = Team(hub, Notebook, worker)
        frame = team.prefix("a", 5, "writer")
        self.assertEqual(frame.get("limit"), 1)
        self.assertEqual(team.finish(frame, "", 5)["limit"], 1)
        end = team.finish(frame, "check", 5)
        self.assertEqual((end["limit"], end["calls"]), (1, 64))
        self.assertEqual(len(worker.calls), 63)

    def test_only_one_declared_action_per_turn(self):
        for action in (
            {"tool": "read", "args": {"extra": True}},
            {"tool": "read", "args": []},
            {"tool": "save", "args": {"note": float("nan")}},
            {"tool": "unknown"},
            {"tool": "read", "final": "ok"},
            {"tool": "read", "delegate": "reader", "task": "inspect"},
        ):
            with self.subTest(action=action):
                result = Team(Script(action), Notebook).prefix("a", 5)
                self.assertEqual((result["bad"], result["events"]), (1, []))

    def test_diagnostic_treatment_occurs_at_first_delegation_after_tool(self):
        hub = Script(
            {"tool": "read"},
            {"delegate": "reader", "task": "inspect"},
            "clarified",
            {"delegate": "clerk", "task": "draft"},
            {"final": "ok"},
        )
        worker = Script({"report": "checked"}, {"report": "done"})
        result = Team(hub, Notebook, worker).dual("a", 7, "both")
        self.assertEqual((result["bad"], result["reached"]), (0, 1))
        self.assertEqual(hub.calls[2][1]["seed"], nonce(7, "treatment", 1))
        self.assertEqual(worker.state(0)["task"], "clarified")
        self.assertEqual(worker.state(1)["task"], "draft")

    def test_delivery_diagnostic_counts_only_writer_handoffs(self):
        hub = Script({"delegate": "reader", "task": "inspect"}, {"final": "ok"})
        worker = Script({"report": "checked"})
        out = Team(hub, Notebook, worker).dual("a", 1, "delivery")
        self.assertEqual(out["reached"], 0)

    def test_worker_cannot_delegate_and_has_its_own_turn_cap(self):
        for actions, calls, bad in [
            ([{"delegate": "reader", "task": "more work"}], 0, 1),
            ([{"tool": "read"}] * 64, 10, 0),
        ]:
            hub = Script({"delegate": "reader", "task": "inspect"}, {"final": "ok"})
            result = Team(hub, Notebook, Script(*actions)).episode(
                "a", 1, "T", "original"
            )
            self.assertEqual((result["calls"], result["bad"]), (calls, bad))
            self.assertEqual(len(hub.calls), 2)

    def test_policy_messages_are_shared_by_training_and_evaluation(self):
        frame = self.team.prefix("a", 5)
        frame["events"].append({"output": "audit only"})
        frame["H"] = 111
        self.assertTrue(hasattr(rollout, "edit_messages"))
        messages = rollout.edit_messages(frame)
        self.assertEqual(
            messages,
            [
                dict(role="system", content=rollout.EDIT + "\n"),
                dict(role="user", content=rollout.dump(frame["context"])),
            ],
        )
        hub = Script("first", "second")
        for i, (style, temp) in enumerate((("train", 1.0), ("policy", 0.7))):
            Team(hub, Notebook).edit(frame, style, i)
            sent, opts = hub.calls[i]
            self.assertEqual(sent, messages)
            self.assertEqual(
                opts, dict(mode="policy", seed=i, temperature=temp, max_new_tokens=256)
            )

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
