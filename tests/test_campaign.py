"""Counterexamples and state-machine tests. No real inputs."""

import unittest
from tests.test_plan import Q
from vs.campaign import routing, expand, PILOT

LOCK = dict(
    B=4,
    N=32,
    h=4,
    W=4,
    L=4,
    A=9,
    ready=True,
    threshold=0.03,
    noise=0.00001,
    default="Step",
    reason="locked",
)


class Controller(unittest.TestCase):
    def run_plan(
        self,
        scope="full",
        final=True,
        locked=LOCK,
        failed="",
        reject=False,
        rollback=False,
        empty=False,
        alt=False,
        reserve=False,
    ):
        q = Q()
        status = q.status
        q.status = lambda: {
            k: ("failed" if k == failed else v) for k, v in status().items()
        }
        for i in range(240):
            expand(
                q, scope=scope, final=final, extra_worker=alt, reserve=reserve, cap=32
            )
            pending = set(q.jobs) - q.done.keys() - {failed}
            if not pending:
                break
            for name in sorted(pending):
                p = q.payload(name)
                self.assertTrue(set(q.jobs[name][1]) <= q.done.keys(), name)
                kind = p["kind"]
                v = dict(
                    passed=True, reached=8, digest={"i": name}, seconds=1, ready=True
                )
                if kind == "lock":
                    v = dict(locked)
                elif kind == "search":
                    v.update(
                        candidate=None if empty else "choice" + str(p["step"]),
                        p_exec=20,
                    )
                elif kind == "vote":
                    v.update(accept=not reject)
                elif kind == "monitor":
                    v.update(rollback=rollback)
                elif kind == "train":
                    v.update(effective=p["end"])
                q.done[name] = v
        else:
            self.fail("unbounded campaign")
        return q

    def test_first_stage_and_pilot_are_not_the_old_schedule(self):
        q = self.run_plan(scope="pilot", final=False)
        self.assertEqual(sum(j[0]["kind"] == "lock" for j in q.jobs.values()), 2)
        for p, _, _ in q.jobs.values():
            self.assertNotIn(p["kind"], ("eval", "seal", "search", "vote"))
            self.assertNotEqual(p.get("split"), "Q")
            if p["kind"] == "train":
                self.assertIn(p["seed"], PILOT)
                if p["start"] == 0:
                    self.assertIsNone(p["parent"])

    def test_trials_are_discarded_and_no_implicit_winner(self):
        for reject in (True, False):
            q = self.run_plan(reject=reject, alt=True)
            self.assertIn("release", q.jobs)
            rows = [
                p for p, _, _ in q.jobs.values() if p.get("path") == "finance.Open.11"
            ]
            self.assertEqual(sum(x["kind"] == "vote" for x in rows), 3)
            train = [x for x in rows if x["kind"] == "train"]
            self.assertEqual(sum(x["end"] - x["start"] for x in train), 32)
            self.assertEqual(train[0]["start"], 0)
            self.assertEqual(train[0]["rule"], "0" if reject else "choice0")
            self.assertTrue(
                all(
                    not x["parent"] or q.payload(x["parent"])["kind"] == "train"
                    for x in train
                )
            )
            self.assertEqual(sum(x["kind"] == "branch" for x in rows), 6)
            self.assertTrue(
                all(
                    "seal" in deps
                    for p, deps, _ in q.jobs.values()
                    if p.get("split") == "V" and p["kind"] == "eval"
                )
            )
            self.assertIn("compare.target.finance.Enhanced.Open", q.jobs)
            self.assertIn("compare.target.finance.alt.Static.Open", q.jobs)

    def test_inadequate_calibration_blocks_promotion(self):
        q = self.run_plan(locked=dict(LOCK, ready=False, reason="coverage"))
        self.assertNotIn("release", q.done)
        self.assertFalse(
            any(j[0]["kind"] in ("search", "branch", "vote") for j in q.jobs.values())
        )

    def test_skipped_critical_result_cannot_release(self):
        for name in (
            "finance.lock",
            "finance.Open.11.vote.0",
            "compare.target.daily_life.Static.Open",
        ):
            q = self.run_plan(failed=name)
            self.assertIn(name, q.jobs)
            self.assertNotIn("release", q.jobs)

    def test_no_signal_and_rollback(self):
        q = self.run_plan(empty=True, final=False)
        self.assertNotIn("holdout.finance", q.jobs)
        self.assertFalse(any(p["kind"] == "vote" for p, _, _ in q.jobs.values()))
        self.assertIn("compare.V.finance.Static.Open", q.jobs)
        q = self.run_plan(rollback=True)
        rows = [
            p
            for p, _, _ in q.jobs.values()
            if p.get("path") == "finance.Open.11" and p["kind"] == "train"
        ]
        self.assertEqual(rows[0]["start"], rows[1]["start"])
        self.assertIsNone(rows[1]["parent"])
        self.assertEqual(rows[1]["rule"], "0")
        self.assertIn("release", q.jobs)

    def test_first_decision_is_reused_and_late_costs_are_prespecified(self):
        q = self.run_plan()
        self.assertNotIn("finance.Single.11.vote.0", q.jobs)
        self.assertIn(
            "finance.Open.11.vote.0", q.payload("finance.Single.11.complete")["events"]
        )
        self.assertIn("compare.target.finance.CostR.Open", q.jobs)
        self.assertIn("compare.target.finance.CostStatic.Open", q.jobs)
        self.assertIn("compare.target.finance.DirectP0.DirectP", q.jobs)

    def test_steps_after_a_long_cooldown(self):
        q = self.run_plan(locked=dict(LOCK, B=3, N=32, h=8))
        self.assertEqual(
            [
                q.payload(k)["step"]
                for k in q.jobs
                if k.startswith("finance.Open.11.audit.")
            ],
            [0, 9, 18],
        )
        self.assertNotIn("finance.Open.11.audit.27", q.jobs)

    def test_even_one_audit_can_be_funded(self):
        from tests.test_calibration import roots
        from vs.calibration import lock

        c = lock(roots(), range(4), p_budget=256)
        self.assertTrue(c["ready"])
        self.assertEqual(c["A"], 1)
        self.assertEqual(routing(c, "Open")[0], [0])

    def test_observation_longer_than_checkpoint_span(self):
        q = self.run_plan(
            locked=dict(LOCK, N=128, h=8, B=64, W=64, L=64), rollback=True
        )
        events = q.payload("finance.Open.11.complete")["events"]
        self.assertEqual(
            [q.payload(k)["step"] for k in events if ".monitor." in k], [64, 128]
        )
        self.assertEqual(q.payload("finance.Open.11.redo.64")["start"], 0)
