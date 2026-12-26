"""Tests only invented Router inputs. No files, weights, labels or services."""

import copy
import json
import unittest

import judge04
import science05 as g
import selector


def sample_views():
    state = dict(
        request="Route synthetic packet",
        role="hub",
        description="Coordinate",
        history=[],
        team=[dict(role="clerk", description="Sort")],
        tools=[dict(name="sort", description="Sort", parameters={})],
    )
    traces = [
        [dict(type="tool", role="hub", tool="sort")],
        [dict(type="message", role="hub", to="clerk")],
    ]
    return [
        dict(
            state=copy.deepcopy(state),
            actions=[f"{tag} alpha", f"{tag} beta"],
            **(dict(traces=copy.deepcopy(traces)) if tag != "target" else {}),
        )
        for tag in ("first", "second", "target")
    ]


class Script:
    def __init__(self, rules=None, replies=None):
        self.rules = iter(rules or [])
        self.replies = iter(replies or [])
        self.calls = []

    def generate(self, messages, **opts):
        obj = json.loads(messages[1]["content"])
        self.calls.append((messages, opts))
        if "traces" in obj:
            reply = next(self.rules)
        else:
            reply = next(self.replies, None)
            if reply is None:
                winner = "beta" if obj["checks"][-1] == "changed?" else "alpha"
                reply = [int(winner in a) * 4 for a in obj["candidates"]]
            if isinstance(reply, list):
                reply = dict(scores=reply)
        text = reply if type(reply) is str else json.dumps(reply)
        return dict(text=text, prompt_ids=[1, 2], generated_ids=[3], finish_reason="eos")


DRAFT = dict(trace=1, event=1, rule="original?")
REVISED = dict(trace=2, event=2, rule="changed?")
WITHDRAW = dict(trace=1, event=1, rule=None)
KEEP = dict(keep=True)
LIMITED = dict(trace=2, event=1, rule=2)


class Science(unittest.TestCase):
    def test_independent_fixed_reference(self):
        target = sample_views()[2]
        engine = Script(replies=[[0, 4], [4, 0], [], []])
        baseline = g.fixed(engine, target, 42)
        self.assertEqual(baseline["projection"], ["limit", "limit", "full"])
        self.assertEqual(baseline["rules"], {})
        self.assertEqual(set(baseline["scores"]), {"Base", "Five"})
        self.assertEqual(
            baseline["picks"],
            dict(Base=1, Five=None, Open=None, Revised=None, Recheck=None, Self=None),
        )
        self.assertEqual(g.validate(baseline), dict(requests=4, prompt_tokens=8, generated_tokens=4))
        self.assertEqual(g.rule_usage(baseline)["requests"], 0)
        self.assertEqual(len(engine.calls), 4)
        self.assertEqual(len({opts["seed"] for _, opts in engine.calls}), 1)
        for messages, _ in engine.calls:
            self.assertNotIn("traces", json.loads(messages[1]["content"]))
        old = copy.deepcopy(baseline)
        for donor in (7, 9):
            model = Script([DRAFT, REVISED, LIMITED, KEEP])
            combined = g.run(model, sample_views(), donor, baseline=baseline, target_i=42)
            self.assertEqual(baseline, old)
            self.assertEqual(len(model.calls), 10)
            self.assertEqual(g.validate(combined)["requests"], 14)
            self.assertEqual(combined["picks"]["Base"], 1)
            self.assertEqual(combined["reasons"]["Five"], "abstain")
            for name in ("Base", "Five"):
                self.assertEqual(combined["scores"][name], baseline["scores"][name])
                self.assertIsNot(combined["scores"][name], baseline["scores"][name])
            self.assertEqual({opts["seed"] for _, opts in model.calls[4:]}, {engine.calls[0][1]["seed"]})
            direct = Script([DRAFT, REVISED, LIMITED, KEEP])
            g.run(direct, sample_views(), donor, target_i=42)
            self.assertEqual(direct.calls[4:8], engine.calls)
            self.assertEqual(direct.calls[:4] + direct.calls[8:], model.calls)

    def test_reuse_invalid_score_and_oversized_fixed(self):
        views = sample_views()
        baseline = g.fixed(Script(replies=["bad"]), views[2], 7)
        engine = Script([dict(rule=None), KEEP, KEEP, KEEP])
        row = g.run(engine, views, 7, baseline=baseline)
        self.assertEqual(len(engine.calls), 4)
        self.assertEqual(g.validate(row)["requests"], 8)
        self.assertEqual(row["reasons"]["Revised"], "invalid")
        views[2]["state"]["request"] = "Q" * 20000
        over = g.fixed(Script(), views[2], 8)
        self.assertEqual(g.validate(over)["requests"], 0)
        self.assertEqual(over["scores"], {})
        self.assertEqual(set(over["picks"].values()), {None})
        script = Script([DRAFT, REVISED, LIMITED, KEEP])
        with self.assertRaises(ValueError):
            g.run(script, views, 7, baseline=baseline)
        self.assertEqual(len(script.calls), 0)
        mixed = g.run(script, views, 7, baseline=over, target_i=8)
        self.assertEqual(g.validate(mixed), g.rule_usage(mixed))

    def test_reject_nonreference_and_bad_indices(self):
        views = sample_views()
        engine = Script()
        with self.assertRaises(ValueError):
            g.fixed(engine, views[2], True)
        with self.assertRaises(ValueError):
            g.run(engine, views, 0, target_i=-1)
        with self.assertRaises(ValueError):
            g.run(engine, views, 0, baseline=g.simulate(views, 0))
        self.assertEqual(engine.calls, [])

    def test_shared_draft_blind_target_and_pairing(self):
        views = sample_views()
        old = copy.deepcopy(views)
        engine = Script([DRAFT, REVISED, LIMITED, KEEP])
        s = g.run(engine, views, 25)
        self.assertEqual(views, old)
        self.assertEqual(g.METHODS, ("Base", "Five", "Open", "Revised", "Recheck", "Self"))
        self.assertEqual(s["picks"], dict(Base=0, Five=0, Open=0, Revised=1, Recheck=0, Self=0))
        self.assertEqual(len(engine.calls), 14)
        self.assertEqual(
            g.validate(json.loads(json.dumps(s))),
            dict(requests=14, prompt_tokens=28, generated_tokens=14),
        )
        self.assertEqual(g.rule_usage(s), dict(requests=4, prompt_tokens=8, generated_tokens=4))
        self.assertTrue(g.changed(s))
        self.assertFalse(g.changed(s, "Self"))
        for j, (messages, opts) in enumerate(engine.calls):
            data = json.loads(messages[1]["content"])
            self.assertEqual(opts["temperature"], 0)
            self.assertEqual(opts["mode"], "base")
            self.assertTrue(messages[0]["content"].startswith(selector.GUARD))
            if j < 4:
                self.assertNotIn("json_schema", opts)
                self.assertNotIn("target", str(data))
                self.assertIn("first" if j in (0, 3) else "second", str(data["traces"]))
                self.assertEqual([e["id"] for e in data["traces"][0]["events"]], [1, 2])
                if j:
                    self.assertEqual(data["previous"], "original?")
                else:
                    self.assertNotIn("previous", data)
                self.assertEqual("options" in data, j == 2)
            else:
                self.assertEqual(opts["json_schema"], judge04.score_schema(2))
                self.assertNotIn("traces", data)
                self.assertEqual(data["candidates"], views[2]["actions"][:: 1 if j % 2 == 0 else -1])
                if j % 2:
                    fwd, fopts = engine.calls[j - 1]
                    self.assertEqual(opts, fopts)
                    data["candidates"].reverse()
                    self.assertEqual(data, json.loads(fwd[1]["content"]))
        for forbidden in ("packet", "alpha", "original?", "changed?", "clerk"):
            self.assertNotIn(forbidden, json.dumps(s))
            self.assertNotIn(forbidden, "".join(g.report([s])))

    def test_rules_identical_on_new_target_with_or_without_overflow(self):
        views = sample_views()
        originals = Script([DRAFT, REVISED, LIMITED, KEEP])
        a = g.run(originals, views, 12)
        for size in (12, 30000):
            alt = copy.deepcopy(views)
            alt[2]["state"]["request"] = "x" * size
            alt[2]["actions"] = ["red", "green"]
            other = Script([DRAFT, REVISED, LIMITED, KEEP])
            b = g.run(other, alt, 12)
            self.assertEqual(a["rules"], b["rules"])
            self.assertEqual(originals.calls[:4], other.calls[:4])
            if size > 20000:
                self.assertEqual(g.validate(b), g.rule_usage(a))
                self.assertEqual(set(b["picks"].values()), {None})
        changed = Script([DRAFT, REVISED, LIMITED, KEEP])
        g.run(changed, views, 13)
        self.assertNotEqual(originals.calls[0][1]["seed"], changed.calls[0][1]["seed"])
        self.assertEqual(len({opts["seed"] for _, opts in originals.calls[1:4]}), 1)

    def test_two_targets_share_only_identical_requests(self):
        class Cache:
            def __init__(self):
                self.data = {}
                self.script = Script([DRAFT, REVISED, LIMITED, dict(trace=1, event=1, rule="another?")])
                self.hits = 0

            def generate(self, messages, **opts):
                key = json.dumps([messages, opts])
                if key not in self.data:
                    self.data[key] = self.script.generate(messages, **opts)
                else:
                    self.hits += 1
                return self.data[key]

        engine = Cache()
        one = sample_views()
        two = sample_views()
        two[2]["state"]["request"] = "Another public task"
        a = g.run(engine, one, 5)
        b = g.run(engine, two, 5)
        self.assertEqual(g.rule_usage(a), g.rule_usage(b))
        self.assertEqual(a["rules"], b["rules"])
        self.assertEqual(engine.hits, 4)
        self.assertEqual(len(engine.script.calls), 28)
        self.assertEqual(sum(opts["max_new_tokens"] for _, opts in engine.script.calls), 3328)
        self.assertEqual(g.validate(a)["requests"] + g.validate(b)["requests"] - engine.hits, 28)

    def test_no_leak_of_later_evidence_into_earlier_stages(self):
        a, b = sample_views(), sample_views()
        b[1]["actions"] = ["single", "double"]
        first = Script([DRAFT, REVISED, LIMITED, KEEP])
        second = Script([DRAFT, REVISED, LIMITED, KEEP])
        g.run(first, a, 8)
        g.run(second, b, 8)
        self.assertEqual(first.calls[0], second.calls[0])
        self.assertEqual(first.calls[3], second.calls[3])
        self.assertNotEqual(first.calls[1], second.calls[1])
        self.assertNotEqual(first.calls[2], second.calls[2])
        self.assertEqual(first.calls[4:], second.calls[4:])
        b[2].update(actions=["1", "2"])
        b[0]["state"]["tools"][0]["description"] = "z" * 30000
        out = g.run(Script([DRAFT, REVISED, LIMITED, KEEP]), b, 9)
        self.assertEqual(out["projection"], ["names", "full", "full"])

    def test_oversize_and_projection(self):
        views = sample_views()
        views[0]["state"]["tools"][0]["parameters"] = {"oversize": "x" * 25000}
        views[1]["actions"][0] = "y" * 25000
        engine = Script([DRAFT, KEEP])
        s = g.run(engine, views, 0)
        self.assertEqual(set(s["rules"]), {"Open", "Self"})
        self.assertNotIn("oversize", str(engine.calls))
        self.assertEqual(s["picks"]["Revised"], None)
        self.assertEqual(s["picks"]["Self"], 0)
        self.assertEqual(s["projection"][1], "limit")
        self.assertNotEqual(s["projection"][0], "full")
        views[0]["state"]["request"] = "x" * 30000
        s = g.run(Script(), views, 0)
        self.assertEqual(g.validate(s)["requests"], 4)
        self.assertEqual(s["rules"], {})

    def test_no_evidence_and_invalid_rule(self):
        s = g.run(Script([dict(rule=None), REVISED, KEEP, WITHDRAW]), sample_views(), 1)
        self.assertEqual(s["rules"]["Open"]["status"], "none")
        self.assertEqual(s["rules"]["Revised"]["status"], "added")
        self.assertEqual(s["rules"]["Self"]["status"], "none")
        self.assertEqual(set(s["scores"]), {"Base", "Five", "Revised"})
        self.assertTrue(g.changed(s))
        for bad in ("not JSON", dict(trace=1, event=3, rule="unsupported"), KEEP, dict(rule=1)):
            s = g.run(Script([bad]), sample_views(), 1)
            self.assertEqual(g.validate(s)["requests"], 5)
            self.assertEqual(set(s["rules"]), {"Open"})
            self.assertIsNone(s["picks"]["Open"])
            self.assertIsNone(s["picks"]["Self"])
            self.assertEqual(s["picks"]["Base"], 0)
            self.assertFalse(g.changed(s))

    def test_reuse_and_rejection(self):
        s = g.run(Script([DRAFT, WITHDRAW, dict(trace=1, event=1, rule=True), DRAFT]), sample_views(), 2)
        self.assertEqual(s["rules"]["Self"]["status"], "kept")
        self.assertEqual(s["rules"]["Revised"]["source"], "Base")
        self.assertTrue(g.changed(s))
        self.assertEqual(s["rules"]["Recheck"]["status"], "invalid")
        self.assertIsNone(s["picks"]["Recheck"])
        self.assertEqual(g.validate(s)["requests"], 10)
        s = g.run(Script([DRAFT, REVISED, LIMITED, REVISED]), sample_views(), 2)
        self.assertEqual(s["rules"]["Self"]["source"], "Revised")
        self.assertEqual(g.validate(s)["requests"], 14)

    def test_distinct_nonselections(self):
        for f, r, reason in [
            ([4, 4], [0, 0], "tie"),
            ([], [], "abstain"),
            ([], [1, 2], "partial"),
            ([4, 0], [4, 0], "unstable"),
            ([0], [1, 0], "invalid"),
        ]:
            with self.subTest(reason=reason):
                s = g.run(Script([dict(rule=None), KEEP, KEEP, KEEP], [f, r]), sample_views(), 3)
                self.assertEqual(s["reasons"]["Revised"], reason)
                self.assertIsNone(s["picks"]["Revised"])
                self.assertEqual(g.validate(s)["requests"], 8)

    def test_bad_inputs_and_transport(self):
        for mutate in (
            lambda v: v[2].update(traces=[]),
            lambda v: v[1]["traces"][0][0].update(output="leak"),
            lambda v: v[0]["state"].update(hidden="leak"),
            lambda v: v[1]["state"].update(history=[{}]),
            lambda v: v[2].update(actions=["same", "same"]),
        ):
            views = sample_views()
            mutate(views)
            with self.assertRaises(ValueError):
                g.run(Script([DRAFT, KEEP, KEEP, KEEP]), views, 4)
        with self.assertRaises(StopIteration):
            g.run(Script(), sample_views(), 2)

    def test_storage_and_simulation(self):
        first = g.simulate(sample_views(), 8)
        self.assertEqual(first, g.simulate(sample_views(), 8))
        self.assertGreater(g.validate(first)["requests"], 0)
        for mutate in (
            lambda s: s.update(body="secret"),
            lambda s: s["rules"]["Open"].update(status="kept"),
            lambda s: s["picks"].update(Base=True),
            lambda s: s["scores"]["Base"][0].update(scores=[1]),
            lambda s: s["scores"].update(unused=[]),
            lambda s: s["rules"]["Self"].update(source="forged"),
            lambda s: s["reasons"].update(Revised="forged"),
        ):
            bad = copy.deepcopy(first)
            mutate(bad)
            with self.assertRaises(ValueError):
                g.validate(bad)
        self.assertTrue(g.report([]))
        self.assertLess(len("\n".join(g.report([first] * 50))), 650)

    def test_worst_case(self):
        other = dict(trace=2, event=1, rule="one more?")
        engine = Script([DRAFT, REVISED, LIMITED, other])
        result = g.run(engine, sample_views(), 3)
        self.assertEqual(g.validate(result)["requests"], 16)
        self.assertEqual(sum(o["max_new_tokens"] for _, o in engine.calls), 2176)


if __name__ == "__main__":
    unittest.main()
