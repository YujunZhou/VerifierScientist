import unittest

from tests.test_plan import Q
from vs import reward, study
from tests.legacy_plan import expand
from vs.rollout import Team
from vs.sim import Lab, LabModel

PROGRAM = '[{"then":"H","when":{"stage":"no"}}]'
POOL = {"0": "0", "1": PROGRAM}


class Decisions(unittest.TestCase):
    def test_independent_streams_shared_prefixes(self):
        self.assertTrue(hasattr(study, "estimate"))
        t = Team(LabModel(miss=True), Lab)
        q = list("abcd")
        seen = set()
        original = t.finish

        def capture(p, m, s, **kw):
            seen.add(s)
            return original(p, m, s, **kw)

        t.finish = capture
        static = study.estimate(t, q, "first", POOL, 11)
        sampled = seen.copy()
        seen.clear()
        trial = study.selection_panel(t, q, "first", 11, len(POOL))
        self.assertTrue(sampled and seen and not sampled.intersection(seen))
        self.assertEqual(static["prefixes"], trial["prefixes"])
        self.assertEqual(static["q_exec"], 512)
        self.assertEqual(trial["q_exec"], 256)
        self.assertEqual(set(static["table"]), {"0", "1"})
        self.assertGreater(static["table"]["1"]["S"], static["table"]["0"]["S"])
        self.assertEqual(static["winner"], "1")
        self.assertNotEqual(
            static["prefixes"], study.estimate(t, q, "first", POOL, 23)["prefixes"]
        )

    def test_unreached_requests_stay(self):
        self.assertTrue(hasattr(study, "estimate"))

        class Missing(Team):
            def prefix(self, *args, **kw):
                return dict(
                    H=1,
                    WH=0,
                    RH=1,
                    L=0,
                    C=0.0,
                    Y=0.0,
                    bad=0,
                    calls=0,
                    limit=0,
                    missing_asset=0,
                )

        t = Missing(LabModel(), Lab)
        a = study.estimate(t, list("abcd"), "first", POOL, 11)
        self.assertEqual(a["table"]["0"]["B"], 1)
        self.assertEqual(a["table"]["1"]["B"], 1)
        self.assertEqual(a["hits"], 0)
        self.assertIsNone(a["winner"])

    def test_group_balancing(self):
        self.assertTrue(hasattr(reward, "native_slot"))
        for n in (64, 96, 128):
            chosen = [
                reward.native_slot(
                    dict(
                        arm="DirectMatched",
                        split="P" if j < 3 else "Q",
                        step=step,
                        index=24 * (step - 1) + 18 + j,
                        native_groups=n,
                    )
                )
                for step in range(29, 113)
                for j in range(6)
            ]
            self.assertEqual(sum(chosen), n)
            self.assertGreater(sum(chosen[:252]), 0)
            self.assertGreater(sum(chosen[252:]), 0)


class Campaign(unittest.TestCase):
    def simulate(self, missing=None):
        q = Q()
        status = q.status
        q.status = lambda: {
            k: ("failed" if k == missing else v) for k, v in status().items()
        }
        for _ in range(100):
            expand(q, scope="full", reserve=False, final=True)
            for k, (p, deps, _) in list(q.jobs.items()):
                if k in q.done or k == missing:
                    continue
                self.assertTrue(set(deps) <= q.done.keys(), k)
                q.done[k] = dict(
                    unique=list(POOL),
                    programs=POOL,
                    passed=True,
                    winner="1" if p["kind"] != "fit" else "0",
                    eval={"Y": 0.6},
                    scale={"1": [1.0, 0.0]},
                    seconds=12 if p["kind"] == "trial" else 10,
                )
        return q

    def test_coverage_and_cost(self):
        q = self.simulate()
        self.assertEqual(
            len([k for k in q.jobs if q.payload(k)["kind"] == "rules"]), 10
        )
        self.assertIn("compare.target.finance.Static.Step", q.done)
        self.assertIn("compare.target.finance.CostFit.Step", q.done)
        self.assertIn("compare.target.finance.DirectMatched.Step", q.done)
        self.assertIn("compare.target.finance.Scale.Step", q.done)
        self.assertIn("release", q.done)
        for p, _, _ in q.jobs.values():
            if p["kind"] == "trial":
                self.assertEqual(p["stream"], "trial")
                self.assertIn(p["rule"], ("0", PROGRAM, "sham"))

    def test_missing_selection_blocks_complete_release(self):
        q = self.simulate("finance.fit.71")
        self.assertNotIn("release", q.jobs)
        self.assertTrue(any("trial" in k and k.startswith("finance.") for k in q.jobs))


class AddedComparisons(unittest.TestCase):
    def test_selection_is_not_claimed_on_abstention(self):
        q = Campaign().simulate()
        self.assertIn("compare.target.finance.regret", q.done)
        for x in ("Greedy", "OnePass", "StepGate", "Cov", "Fixed"):
            self.assertIn("compare.target.finance." + x + ".Step", q.done)
        self.assertIn("abstentions", q.payload("compare.target.finance.Fit.Step"))
        q = Q()
        for _ in range(105):
            expand(q, scope="full", reserve=False, final=True)
            for k in q.jobs:
                q.done[k] = dict(
                    unique=["0"],
                    programs={"0": "0"},
                    passed=True,
                    eval=dict(Y=0.5),
                    seconds=8,
                )
        self.assertIn("release", q.done)
        self.assertEqual(
            q.payload("compare.target.finance.Direct.Step")["abstentions"], 5
        )
        self.assertEqual(q.payload("compare.target.finance.Fit.Step")["abstentions"], 5)

    def test_strong_frozen_control_and_noise(self):
        self.assertTrue(hasattr(study, "fixed_baseline"))
        t = Team(LabModel(), Lab)
        result = study.fixed_baseline(t, list("abcd"), "first", 11)
        self.assertEqual(result["q_exec"], 1024)
        self.assertIn(result["style"], ["template", "excerpt", "original", "policy"])
        out = study.noise_panel(t, list("abcd"), "first")
        self.assertEqual(out["branches"], 128)
        self.assertEqual(out["within"], 0)


class SafetyOfClaims(unittest.TestCase):
    def test_no_opportunity_has_no_winners(self):
        class Missing(Team):
            def prefix(self, *args, **kw):
                return dict(
                    H=0, WH=0, RH=0, L=0, C=1.0, Y=1.0, bad=0, limit=0, missing_asset=0
                )

        team = Missing(LabModel(), Lab)
        out = study.estimate(team, list("abcd"), "first", POOL, 11)
        self.assertIsNone(out["by_F"])
        self.assertIsNone(out["by_cov"])
        self.assertIsNone(
            study.fixed_baseline(team, list("abcd"), "first", 11)["winner"]
        )

    def test_independent_alt_and_no_optional_extension_before_release(self):
        q = Q()
        for _ in range(120):
            expand(q, scope="full", reserve=True, extra_worker=True, final=True)
            for k, (p, _, _) in list(q.jobs.items()):
                if k.endswith(".224"):
                    self.assertIn("release", q.done)
                q.done[k] = dict(
                    unique=list(POOL),
                    programs=POOL,
                    passed=True,
                    winner="0",
                    eval={"Y": 0.6},
                    scale={},
                    seconds=10,
                )
        self.assertIn("compare.target.finance.alt.Static.Step", q.done)
        self.assertIn("release", q.done)
        self.assertIn("finance.R.11.224", q.done)

    def test_generated_reward_transport(self):
        team = Team(LabModel(miss=True), Lab)
        rule = study.discover(team, list("abcd"), "first")["programs"]["1"]
        frame = team.prefix("t", 42)
        row = dict(arm="Rule1", step=29, split="T", suffix=66, scale=1.0, rule="0")
        untouched = reward.evaluate(team, frame, "send", row)
        changed = reward.evaluate(team, frame, "send", dict(row, rule=rule))
        self.assertAlmostEqual(changed["score"], 0.85 * untouched["score"])
        self.assertEqual(changed["C"], untouched["C"])
        self.assertEqual(
            reward.evaluate(team, frame, "draft only", row),
            reward.evaluate(team, frame, "draft only", dict(row, rule=rule)),
        )


class Integrity(unittest.TestCase):
    def test_report_distinguishes_trial_and_gate(self):
        from vs.report import flatten

        row = flatten(dict(by_S="1", winner=None, by_F="0"))
        self.assertEqual(row["selected"], 1)
        self.assertIsNone(row["selected_gate"])

    def test_prefix_cache_tampering(self):
        import json
        import tempfile
        from pathlib import Path

        from vs.dispatch import FatalError
        from vs.verl_job import _prefixes

        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)

            def load():
                return _prefixes(
                    cache,
                    Team(LabModel(), Lab),
                    list("abcd"),
                    "first",
                    11,
                    2,
                    "T",
                    4,
                    lambda: None,
                )

            content = load()
            self.assertEqual(content, load())
            content["frames"][0]["context"]["recipient"] = "unknown"
            next(cache.glob("*.json")).write_text(json.dumps(content))
            self.assertRaises(FatalError, load)

    def test_opportunity_fallback_has_noise_for_writer(self):
        q = Q()
        for _ in range(10):
            expand(q, scope="full", reserve=False)
            for k in q.jobs:
                q.done[k] = dict(passed=(".first." not in k), reached=2)
        self.assertTrue(
            any(
                p.get("mode") == "noise" and p.get("timing") == "writer"
                for p, _, _ in q.jobs.values()
            )
        )


class FinalReview(unittest.TestCase):
    def test_no_credit_for_a_single_reached_q_task(self):
        class Single(Team):
            def prefix(self, k, *args, **kw):
                if k == "a":
                    return super().prefix(k, *args, **kw)
                return dict(H=0, WH=0, RH=0, L=0, C=0.0, Y=0.0)

        r = study.estimate(
            Single(LabModel(miss=True), Lab), list("abcd"), "first", POOL, 11
        )
        self.assertIsNone(r["winner"])
        self.assertEqual(r["q_task_hits"], [8, 0, 0, 0])
        self.assertEqual(r["q_eligible_hits"], 1)
        reached = study.estimate(
            Team(LabModel(miss=True), Lab), ["a"], "first", POOL, 11
        )
        self.assertAlmostEqual(r["table"]["0"]["C"], reached["table"]["0"]["C"] / 4)

    def test_first_and_iterated_single_winners_have_equal_selection(self):
        t = Team(LabModel(miss=True), Lab)
        out = study.discover(t, list("abcd"), "first")
        self.assertNotEqual(out["first_program"], "0")
        self.assertEqual(out["top_program"], out["first_program"])
        q = Campaign().simulate()
        for key in (
            "OnePass.MultiPass",
            "Greedy.MultiPass",
            "R.MultiPass",
            "MultiPass.Step",
        ):
            self.assertIn("compare.target.finance." + key, q.done)
            self.assertIn("compare.V.finance." + key, q.done)

    def test_effective_signal_is_not_handoff_count(self):
        from vs.verl_job import signal_counts

        t = Team(LabModel(miss=True), Lab)
        p = t.prefix("t", 42)
        row = dict(arm="Rule1", step=29, split="T", suffix=66, scale=1.0, rule=PROGRAM)
        send = reward.evaluate(t, p, "send", row)
        ok = reward.evaluate(t, p, "draft only", row)
        same = signal_counts([[ok] * 8, [send] * 8])
        self.assertEqual(same["changed_actions"], 8)
        self.assertEqual(same["changed_rewards"], 8)
        self.assertEqual(same["changed_groups"], 0)
        contrast = signal_counts([[ok] * 4 + [send] * 4])
        self.assertEqual(contrast["changed_groups"], 1)
        self.assertEqual(contrast["changed_actions"], 4)
