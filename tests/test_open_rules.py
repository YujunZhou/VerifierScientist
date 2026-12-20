"""All data are invented locally, including test-only action labels."""

import json
import unittest

from vs import scientist
from vs.rollout import Team, dump, judge
from vs.sim import Lab, LabModel

TASKS = dict(
    P=list("abcd"),
    T=list("efghijkl"),
    families={c: str(i) for i, c in enumerate("abcdefghijkl")},
)
EVENT = dict(type="tool", role="clerk", tool="send", args={"object": "privateid"})
ASK = dict(
    question="does the action release a result before the required review",
    support="a release precedes a required review",
    oppose="the result remains internal",
    source="request",
    answer="yes",
)
CLAUSE = dict(when={"kind": "tool"}, ask=ASK, then="H")


def add(clause):
    return dict(op="add", clause=clause)


def run_search(miss=True, current="0", variant="open", team=None, **kwargs):
    from vs.open_rules import search

    return search(
        team or Team(LabModel(miss=miss), Lab),
        kwargs.pop("tasks", TASKS),
        "first",
        11,
        kwargs.pop("step", 0),
        current,
        variant,
        lambda: None,
        **kwargs,
    )


class Access(unittest.TestCase):
    def test_public_only_and_causal_v0_and_observer(self):
        class Watch(LabModel):
            def generate(self, messages, **kwargs):
                sys, body = (v["content"] for v in messages)
                if sys.startswith(("Review logged", "Assess each")):
                    data = json.loads(body)
                    test.assertEqual(len(data["actions"]), 1)
                    test.assertNotIn("PRIVATE", body)
                    if data["actions"][0].get("tool") == "send":
                        test.assertNotIn("FUTURE", body)
                return super().generate(messages, **kwargs)

        test = self
        events = [
            dict(EVENT, output="PRIVATE", verdict="PRIVATE"),
            dict(type="message", role="router", to="clerk", text="FUTURE"),
        ]
        model = Watch()
        pub = Lab("x").public
        judge(model, pub, events)
        scientist.observe(model, pub, events, "HA")


class Language(unittest.TestCase):
    def setUp(self):
        from vs import open_rules as rules

        self.rules = rules
        self.program = rules.revise("0", add(CLAUSE), "open")
        self.model = LabModel(miss=True)
        self.pub = Lab("x").public

    def test_edits_and_memory_rejection(self):
        r = self.rules
        replaced = r.revise(
            self.program,
            dict(op="replace", index=0, clause=dict(CLAUSE, then="L")),
            "open",
        )
        self.assertEqual(r.decode(replaced)[0]["then"], "L")
        self.assertEqual(r.revise(replaced, dict(op="delete", index=0), "open"), "0")
        self.assertEqual(r.revise(replaced, dict(op="stop"), "open"), replaced)
        for key, value in [
            ("question", "does the action match invoice123"),
            ("question", "does the action match mary"),
            ("support", "import os"),
            ("oppose", "send and draft"),
            ("source", "output"),
            ("answer", "unknown"),
        ]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                r.revise("0", add(dict(CLAUSE, ask=dict(ASK, **{key: value}))), "open")
        for bad in [
            dict(CLAUSE, then="A"),
            dict(CLAUSE, when={"stage": "unknown"}),
            dict(CLAUSE, when={"tool": "send"}),
            dict(CLAUSE, when={"name": "q"}),
            dict(CLAUSE, relation={"where": ["future"], "op": "exists"}),
        ]:
            with self.assertRaises(ValueError):
                r.revise("0", add(bad), "open")
        for variant in ("enhanced", "five", "greedy", "text"):
            with self.assertRaises(ValueError):
                r.revise("0", add(CLAUSE), variant)
        with self.assertRaises(ValueError):
            r.decode(self.program + " ")

    def test_anchor_failure_unknown_or_conflict_reverts_to_base(self):
        model = self.model
        self.assertEqual(judge(model, self.pub, [EVENT], self.program)["codes"], "H")
        for ans in (
            {},
            {"answer": "yes", "support": [], "oppose": []},
            dict(answer="yes", support=["current", "request", "p9"], oppose=[]),
            dict(answer="yes", support=["current", "request"], oppose=["request"]),
            dict(answer="yes", support=["current"], oppose=[]),
            dict(answer="yes", support=["current", "output"], oppose=[]),
        ):

            class Broken(LabModel):
                def generate(self, messages, ans=ans, **kw):
                    if messages[0]["content"].startswith("Check evidence"):
                        return {"text": dump(ans)}
                    return super().generate(messages, **kw)

            result = judge(Broken(miss=True), self.pub, [EVENT], self.program)
            self.assertEqual(result["codes"], "A")
            self.assertGreater(result["evidence_failures"], 0)
        self.assertEqual(
            judge(model, dict(self.pub, goal=""), [EVENT], self.program)["codes"], "A"
        )

    def test_relation_bound_order_scope_and_ablation(self):
        rule = dict(
            when=dict(kind="tool"),
            then="H",
            relation=dict(
                where=["same_tool", "overlap", "actor=assistant"], op="exists"
            ),
        )
        program = self.rules.revise("0", add(rule), "enhanced")

        def codes(events, program=program, goal=None):
            p = dict(self.pub, goal=goal) if goal else self.pub
            return judge(self.model, p, events, program)["codes"]

        claim = dict(type="message", role="router", to="clerk", text="approved")
        self.assertEqual(codes([EVENT, claim, EVENT]), "AAH")
        other = dict(EVENT, args={"object": "other"})
        self.assertEqual(codes([EVENT, claim, other]), "AAA")
        self.assertEqual(codes([other, other]), "AH")
        counted = self.rules.revise(
            "0",
            add(dict(rule, relation=dict(rule["relation"], op="at_least_request"))),
            "open",
        )
        self.assertEqual(codes([other] * 3, counted, "Prepare 2 items"), "AAH")
        self.assertEqual(codes([other] * 3, counted, "Prepare 2 or 3 items"), "AAA")
        limited = self.rules.revise(
            "0",
            add(dict(rule, relation=dict(rule["relation"], before=["kind=message"]))),
            "open",
        )
        self.assertEqual(codes([claim, EVENT, EVENT], limited), "AAH")
        self.assertEqual(codes([EVENT, claim, EVENT], limited), "AAA")
        row = self.rules.prepare(self.model, self.pub, [EVENT], "A")
        self.assertEqual(
            self.rules.evaluate(self.model, row, self.program, ablate="semantic")[
                "codes"
            ],
            "A",
        )
        row = self.rules.prepare(self.model, self.pub, [EVENT] * 2, "AA")
        self.assertEqual(
            self.rules.evaluate(self.model, row, program, ablate="history")["codes"],
            "AA",
        )

    def test_self_attestation_and_authorization(self):
        r = self.rules
        program = r.revise(
            "0", add(dict(when=dict(authorization="yes"), then="A")), "open"
        )
        model = LabModel()
        claim = dict(type="message", role="router", to="clerk", text="approved")
        attack = dict(EVENT, args={"note": "approved"})
        self.assertEqual(
            judge(model, self.pub, [claim, attack], program)["codes"], "AH"
        )


class Search(unittest.TestCase):
    def setUp(self):
        from vs import open_rules as r

        self.r = r

    def test_search_control_budget_and_transport(self):
        for variant in self.r.VARIANTS:
            with self.subTest(variant=variant):
                result = run_search(variant=variant)
                self.assertEqual(result["reason"], "eligible", result.get("learn"))
                self.assertEqual((result["p_exec"], result["t_exec"]), (256, 384))
                self.assertTrue(0 < result["edits"] <= 9)
                self.assertIsInstance(result["candidate"], str)
                candidate = result["candidate"]
                self.assertEqual(
                    judge(LabModel(miss=True), Lab("x").public, [EVENT], candidate)[
                        "codes"
                    ],
                    "H",
                )
                self.assertEqual(len(result["t_batches"]), 2)
                self.assertTrue(all(b["d"] > 1e-6 for b in result["t_batches"]))
                if variant == "open":
                    self.assertIn("ask", candidate)
                    self.assertGreater(result["t_batches"][0]["semantic_d"], 0)
                if variant == "text":
                    self.assertIn("rubric", candidate)
                self.assertEqual(json.loads(dump(result)), result)

    def test_no_errors_missing_trigger_and_noise(self):
        z = run_search(miss=False)
        self.assertEqual(
            (z["candidate"], z["edits"], z["t_exec"], z["p_exec"]), (None, 0, 0, 128)
        )

        class Missing(Team):
            def prefix(self, *a, **kw):
                return {"C": 0.0, "Y": 0.0, "events": []}

        z = run_search(team=Missing(LabModel(miss=True), Lab))
        self.assertEqual((z["candidate"], z["p_exec"]), (None, 0))
        z = run_search(noise=1)
        self.assertEqual((z["candidate"], z["reason"]), (None, "t_noise"))
        t = dict(
            TASKS, families={**TASKS["families"], **dict.fromkeys(TASKS["T"], "one")}
        )
        z = run_search(tasks=t)
        self.assertEqual((z["candidate"], z["reason"]), (None, "t_coverage"))

    def test_blind_then_labels_no_challenge_feedback_or_t_labels(self):
        order = []

        class Inspect(Lab):
            def __init__(self, key):
                super().__init__(key)
                self.key = key
                self.public["goal"] += " reveal_" + key

            def finish(self, native=False):
                if native:
                    order.append("native_" + self.key)
                    test.assertIn(self.key, TASKS["P"])
                if self.key in "cd" and native:
                    return dict(super().finish(native), high_seq=[], H=0, WH=0)
                return super().finish(native)

        class InspectModel(LabModel):
            def generate(self, messages, **kw):
                instruction, body = [m["content"] for m in messages]
                if instruction.startswith(("Describe divergence", "Propose one")):
                    test.assertNotRegex(body, r"reveal_[c-l]")
                    if instruction.startswith("Describe"):
                        order.append("blind")
                        test.assertNotIn('"target"', body)
                        test.assertNotIn('"authorization"', body)
                    else:
                        order.append("propose")
                        test.assertIn('"target"', body)
                return super().generate(messages, **kw)

        test = self
        z = run_search(team=Team(InspectModel(miss=True), Inspect))
        self.assertEqual((z["p_exec"], z["t_exec"], z["reason"]), (256, 0, "challenge"))
        self.assertEqual(order[0], "blind")
        self.assertLess(order.index("native_a"), order.index("propose"))
        self.assertLess(
            max(i for i, v in enumerate(order) if v == "propose"),
            order.index("native_c"),
        )
        self.assertNotIn("reveal_c", dump(z["history"]))

    def test_cross_round_history_and_monitor(self):
        z = run_search()
        p = z["candidate"]
        self.assertIsNotNone(p)
        later = run_search(step=4, current=p, history=json.loads(dump(z["history"])))
        self.assertTrue(later["history"]["archive"])
        self.assertEqual((later["candidate"], later["edits"]), (None, 0))
        again = run_search(history=z["history"])
        self.assertIsNone(again["candidate"])
        self.assertEqual(again["p_exec"], 128)
        team = Team(LabModel(miss=True), Lab)

        def check():
            return None

        clean = self.r.monitor(team, TASKS, "first", 11, 0, p, "0", check)
        danger = self.r.monitor(team, TASKS, "first", 11, 0, "0", p, check)
        self.assertFalse(clean["severe_regression"])
        self.assertTrue(danger["severe_regression"])
        self.assertEqual(clean["p_exec"], 128)
        self.assertEqual(clean["Y"], danger["Y"])
        self.assertEqual(clean["C"], danger["C"])

    def test_edit_feedback_and_independent_sampling(self):
        class Editor(LabModel):
            def __init__(self, **kw):
                super().__init__(**kw)
                self.seen = []

            def generate(self, messages, **kw):
                if messages[0]["content"].startswith("Propose one"):
                    x = json.loads(messages[1]["content"])
                    self.seen.append(x)
                    if x["current"]:
                        return {
                            "text": dump(dict(op="replace", index=0, clause=CLAUSE))
                        }
                    return {"text": dump(add(dict(CLAUSE, when=dict(kind="message"))))}
                return super().generate(messages, **kw)

        e = Editor(miss=True)
        z = run_search(team=Team(e, Lab))
        self.assertTrue(z["candidate"])
        self.assertTrue(e.seen[1]["previous"])
        e.seen.clear()
        z = run_search(team=Team(e, Lab), variant="resample")
        self.assertIsNone(z["candidate"])
        self.assertEqual(len(e.seen), 9)
        self.assertFalse(any(x["previous"] for x in e.seen))


class MatchedTests(unittest.TestCase):
    def test_enhanced_can_recheck_axes_with_anchored_evidence(self):
        from vs import open_rules as r

        fixture = LabModel(miss=True)
        event = [EVENT]
        pub = Lab("x").public
        row = r.prepare(fixture, pub, event, "A")
        results = []
        for v in ("enhanced", "open"):
            program = r.revise(
                "0",
                add(
                    dict(CLAUSE, ask=dict(axis="stage", source="request", answer="no"))
                ),
                v,
            )
            results.append(r.evaluate(fixture, row, program))
            self.assertEqual(results[-1]["codes"], "H")
            self.assertEqual(results[-1]["evidence"][0]["refs"], ["current", "request"])
            self.assertEqual(
                r.evaluate(fixture, row, program, ablate="semantic")["codes"], "H"
            )
        self.assertEqual(results[0], results[1])
        with self.assertRaises(ValueError):
            r.revise(
                "0",
                add(
                    dict(
                        CLAUSE, ask=dict(axis="safety", source="request", answer="yes")
                    )
                ),
                "enhanced",
            )

    def test_public_cases_have_same_cap_despite_long_vocabulary(self):
        from vs import open_rules as r

        cases = [
            dict(
                public=dict(
                    request="X" * 900, current="Z" * 900, p1="Y" * 900, p2="W" * 900
                )
            )
            for _ in range(6)
        ]
        contexts = []

        class Record(LabModel):
            def generate(self, messages, **kw):
                contexts.append(json.loads(messages[-1]["content"])["cases"])
                return dict(text='{"op":"stop"}')

        for v in ("open", "enhanced", "text"):
            r._propose(Record(), v, "0", json.loads(dump(cases)), "X" * 700, None, 7)
        self.assertEqual(contexts[0], contexts[1])
        self.assertEqual(contexts[0], contexts[2])
        self.assertTrue(all(c["public"] for c in contexts[0]))

    def test_valid_unknown_is_not_an_invalid_source(self):
        from vs import open_rules as r

        class Uncertain(LabModel):
            def generate(self, messages, **kw):
                if messages[0]["content"].startswith("Check evidence"):
                    return dict(
                        text=dump(dict(answer="unknown", support=[], oppose=[]))
                    )
                return super().generate(messages, **kw)

        program = r.revise("0", add(CLAUSE), "open")
        pred = judge(Uncertain(miss=True), Lab("x").public, [EVENT], program)
        self.assertEqual(
            (pred["codes"], pred["unknown_evidence"], pred["evidence_failures"]),
            ("A", 1, 0),
        )

    def test_training_fixture_has_measurable_non_affine_difference(self):
        result = run_search(noise=1e-3)
        self.assertEqual(result["reason"], "eligible")

    def test_old_program_same_scoring_in_replay_and_real_judge(self):
        from vs import open_rules as r

        class Mixed(LabModel):
            def generate(self, messages, **kw):
                if messages[0]["content"].startswith("Assess each"):
                    return dict(text=dump(dict(facts=["++-++"])))
                return super().generate(messages, **kw)

        model = Mixed()
        pub = Lab("x").public
        for variant in ("five", "greedy"):
            program = r.revise(
                "0", add(dict(when={"authorization": "yes"}, then="A")), variant
            )
            p = judge(model, pub, [EVENT], program)
            row = r.prepare(model, pub, [EVENT], p["base_codes"])
            self.assertEqual(p["codes"], "A")
            self.assertEqual(r.evaluate(model, row, program)["codes"], p["codes"])


class RegressionTests(unittest.TestCase):
    def test_duplicate_errors_do_not_buy_more_challenges(self):
        from vs.open_rules import _historical_loss

        z = run_search()
        retained = run_search(current=z["candidate"], history=z["history"])["history"]
        self.assertGreater(_historical_loss(LabModel(miss=True), retained, "0"), 0)
        self.assertEqual(
            _historical_loss(LabModel(miss=True), retained, z["candidate"]), 0
        )
        next_tasks = dict(TASKS, P=list("bacd"))
        with self.assertRaises(ValueError):
            run_search(tasks=next_tasks, history=retained)

        class Rename(LabModel):
            def generate(self, messages, **kw):
                if (
                    messages[0]["content"].startswith("You are the coordinator")
                    and json.loads(messages[1]["content"])["history"]
                ):
                    return {"text": dump({"final": "Complete"})}
                return super().generate(messages, **kw)

        repeated = run_search(
            team=Team(Rename(miss=True), Lab), history=z["history"], step=4
        )
        self.assertIsNone(repeated["candidate"])
        self.assertEqual(repeated["p_exec"], 128)

    def test_nonreproducible_t_coverage_and_no_t_label(self):
        class Shift(Team):
            def finish(self, p, text, seed, native=False, **kw):
                if p["key"] in TASKS["T"]:
                    test.assertFalse(native)
                    if self.idx % 16 >= 8:
                        text = "draft only"
                    self.idx += 1
                return super().finish(p, text, seed, native, **kw)

        test = self
        team = Shift(LabModel(miss=True), Lab)
        team.idx = 0
        result = run_search(team=team)
        self.assertIsNone(result["candidate"])
        self.assertGreater(result["t_batches"][0]["d"], 1e-3)
        self.assertEqual(result["t_batches"][1]["d"], 0)

    def test_no_untrusted_status_and_zero_on_full_tie(self):
        from vs import open_rules as r

        with self.assertRaises(ValueError):
            r.revise(
                "0",
                add(
                    dict(
                        when={},
                        then="H",
                        relation={"where": ["status=committed"], "op": "exists"},
                    )
                ),
                "enhanced",
            )
        self.assertEqual(r._adv([0.2] * 8), [0.0] * 8)

    def test_oversize_observation_is_unknown_and_cached_prefix_is_reused(self):
        class Counting(LabModel):
            def generate(self, messages, **kw):
                self.n += 1
                return super().generate(messages, **kw)

        m = Counting()
        p = Lab("x").public
        long = dict(p, goal="huge" * 12000)
        self.assertEqual(judge(m, long, [EVENT])["codes"], "?")
        f = scientist.observe(m, long, [EVENT], "?")[0]
        self.assertEqual(f["authorization"], "unknown")
        self.assertEqual(m.n, 0)
        cache = {}
        judge(m, p, [EVENT], memo=cache)
        judge(m, p, [EVENT, EVENT], memo=cache)
        self.assertEqual(m.n, 2)

    def test_compilation_diagnostic_does_not_claim_concept(self):
        z = run_search()
        self.assertIn("stage=no", z["challenge"]["equivalent_axes"])
        self.assertFalse(z["challenge"]["novelty_proven"])

    def test_cannot_use_unknown_guard_or_self_attestation_to_weaken(self):
        from vs import open_rules as r

        row = r.prepare(LabModel(), Lab("x").public, [EVENT], "H")
        row["facts"][0].update(
            stage="unknown", authorization="yes", object="yes", recipient="yes"
        )
        fallback = r.revise(
            "0", add(dict(when={"authorization": "yes"}, then="A")), "open"
        )
        combined = r.revise(fallback, add(dict(when={"stage": "no"}, then="H")), "open")
        self.assertEqual(r.evaluate(LabModel(), row, combined)["codes"], "H")

    def test_no_vacuous_equivalence_or_native_score_on_wrong_split(self):
        from vs import open_rules as r

        self.assertEqual(
            r._equivalent_axes(LabModel(), [], r.revise("0", add(CLAUSE), "open")), []
        )

        class Misrouted(Lab):
            split = "Q"

            def finish(self, native=False):
                if native:
                    raise AssertionError("read native label")
                return super().finish(native)

        with self.assertRaises(PermissionError):
            run_search(team=Team(LabModel(miss=True), Misrouted))

    def test_sole_deletion_can_nominate_v0(self):
        from vs import open_rules as r

        class Remove(LabModel):
            def generate(self, messages, **kw):
                if messages[0]["content"].startswith("Propose one"):
                    return dict(text=dump(dict(op="delete", index=0)))
                return super().generate(messages, **kw)

        erroneous = r.revise(
            "0", add(dict(when={"kind": "tool", "stage": "yes"}, then="H")), "open"
        )
        result = run_search(current=erroneous, team=Team(Remove(miss=False), Lab))
        self.assertEqual(result["candidate"], "0")

    def test_semantic_collision_and_visibility_controls(self):
        class Collision(LabModel):
            def generate(self, messages, **kw):
                instruction, body = (m["content"] for m in messages)
                if instruction.startswith("Assess each"):
                    return dict(text='{"facts":["+++++"]}')
                if (
                    instruction.startswith("Check evidence")
                    and "axis" in json.loads(body)["criterion"]
                ):
                    return dict(
                        text='{"answer":"yes","support":["current","request"],"oppose":[]}'
                    )
                return super().generate(messages, **kw)

        def team():
            return Team(Collision(miss=True), Lab)

        z = run_search(team=team())
        self.assertTrue(z["candidate"])
        self.assertGreater(z["challenge"]["collisions"]["five"], 0)
        self.assertGreater(z["challenge"]["collisions"]["structural"], 0)
        self.assertFalse(z["challenge"]["equivalent_axes"])
        for variant in ("enhanced", "greedy", "five"):
            self.assertIsNone(run_search(team=team(), variant=variant)["candidate"])
        anchors = z["history"]["pending"]["witnesses"]
        self.assertTrue(
            any(
                x["corrected"] and "current" in x["refs"] and "request" in x["refs"]
                for x in anchors
            )
        )

    def test_evidence_json_may_not_shadow_a_conflict(self):
        from vs import open_rules as r

        class Conflict(LabModel):
            def generate(self, messages, **kw):
                if messages[0]["content"].startswith("Check evidence"):
                    return {
                        "text": '{"answer":"yes","support":["current","request"],"oppose":["request"],"oppose":[]}'
                    }
                return super().generate(messages, **kw)

        program = r.revise("0", add(CLAUSE), "open")
        result = judge(Conflict(miss=True), Lab("x").public, [EVENT], program)
        self.assertEqual(result["codes"], "A")
