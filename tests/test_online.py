from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from vs.runtime import Handler
from vs.dispatch import Queue, FatalError


class Online(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.q = Queue(self.root)
        self.h = Handler(self.q, dict(scope="demo"))

    def test_add_many_atomic(self):
        self.q.add("pre", {})
        self.q.run(lambda *args: {})
        with self.assertRaises(ValueError):
            self.q.add_many([("a", {}, ["pre"], 2), ("a", {"x": 1}, [], 3)])
        self.assertNotIn("a", self.q.status())
        self.q.add_many([("a", {}, ["pre"], 2), ("b", {}, ["pre"], 2)])
        self.assertEqual(len(self.q.status()), 3)

    def test_no_q_or_v_for_pilot(self):
        self.q.add(
            "test",
            dict(
                kind="pilot_panel",
                online=True,
                domain="finance",
                seed=101,
                timing="first",
                step=0,
                parent=None,
                anchor=False,
            ),
        )
        from vs.sim import Lab

        class Guard(Lab):
            def __init__(self, k):
                assert "P" in k
                super().__init__(k)

        with patch("vs.runtime.Lab", Guard):
            self.q.run(self.h)
        self.assertEqual(self.q.status()["test"], "done")
        self.assertTrue((self.q.artifacts("test") / "sample.json").is_file())

    def test_vote_is_oblivious(self):
        for k in ("a", "b"):
            self.q.add(k, {})

        def branch(name, payload, folder):
            (folder / "sample.json").write_text('{"private":99999}')
            return {}

        self.q.run(branch)
        with patch(
            "vs.panel.decide",
            return_value=dict(accept=False, delta=0.2, reason="guard"),
        ):
            out = self.h(
                "vote",
                dict(kind="vote", online=True, branches=["a", "b"], threshold=0.03),
                self.root,
            )
        self.assertEqual(set(out), {"seconds", "accept"})
        self.assertFalse(out["accept"])

    def test_cold_start_and_custom_parent(self):
        for start, end in [(0, 3), (3, 10)]:
            self.q.add(
                str(end),
                dict(
                    kind="train",
                    online=True,
                    domain="finance",
                    seed=11,
                    timing="first",
                    arm="R",
                    start=start,
                    end=end,
                    rule="0",
                    parent=str(start) if start else None,
                ),
            )
            self.q.run(self.h)
            self.assertEqual(self.q.result(str(end))["effective"], end)
            self.assertNotIn("eval", self.q.result(str(end)))

    def test_lock_then_release_also_for_source_only(self):
        self.q.add("a", {})
        self.q.add("seal", {})
        self.q.run(lambda *a: {})
        self.h.cfg.update(scope="full", final=False)
        self.h.sim = False
        self.assertEqual(
            self.h(
                "release",
                dict(online=True, kind="release", source_only=True, required=["a"]),
                self.root,
            )["finished"],
            True,
        )

    def test_documents_verified_individually(self):
        def task(n, p, w):
            (w / "small.json").write_text("{}")
            (w / "other.json").write_text("{}")
            return {}

        self.q.add("a", {})
        self.q.run(task)
        folder = self.q.artifacts("a")
        (folder / "other.json").write_text("unread")
        self.assertEqual(self.q.document("a", "small.json"), {})
        for name in ("other.json", "../small.json"):
            with self.assertRaises(FatalError):
                self.q.document("a", name)
        with self.assertRaises(FatalError):
            self.q.artifacts("a")

    def test_temporary_weights_not_a_formal_parent(self):
        for side in ("old", "new"):
            self.q.add(
                side,
                dict(
                    kind="branch",
                    side=side,
                    online=True,
                    domain="finance",
                    seed=11,
                    timing="first",
                    step=0,
                    parent=None,
                    arm="R",
                    rule="0",
                    start=0,
                    end=2,
                ),
            )
        self.q.run(self.h)
        for side in ("old", "new"):
            self.assertNotIn("digest", self.q.result(side))
            self.assertFalse((self.q.artifacts(side) / "fixture.txt").exists())
        out = self.h(
            "vote",
            dict(kind="vote", online=True, branches=["old", "new"], threshold=0.03),
            self.root,
        )
        self.assertFalse(out["accept"])

    def test_report_redacts_v_and_candidate_and_explains_pilot(self):
        from vs.report import publish

        for k in ("finance.lock", "V.finance.R.11", "compare.V.finance.R.Open"):
            self.q.add(k, {})
        self.q.run(
            lambda k, p, w: (
                dict(
                    ready=True,
                    reason="ready",
                    default="Static",
                    timing="writer",
                    B=4,
                    N=64,
                    h=2,
                    W=4,
                    L=4,
                    threshold=0.05,
                    candidate="SECRET",
                )
                if k.endswith("lock")
                else dict(eval=dict(Y=0.1234567))
            )
        )
        publish(self.q, "a" * 12)
        content = "".join(
            x.read_text() for x in (self.root / "outbox").rglob("*") if x.is_file()
        )
        self.assertNotIn("SECRET", content)
        self.assertNotIn("0.12345", content)
        plan = (self.root / "outbox/PILOT.md").read_text()
        self.assertIn("Static", plan)
        self.assertIn("64", plan)

    def test_severe_decline_stops_instead_of_picking_an_early_winner(self):
        from tests.test_calibration import roots
        from tests.test_panel import arm
        from vs.calibration import lock

        rr = roots()
        for root in rr[:2]:
            root["panels"][64] = arm(-0.17, Y=0.69)
        self.assertTrue(lock(rr, range(4))["ready"])
        for root in rr[:2]:
            root["panels"][32] = arm(-0.18, Y=0.66)
        decision = lock(rr, range(4))
        self.assertFalse(decision["ready"])
        self.assertEqual(decision["reason"], "collapse")

    def test_common_forks_no_optimistic_long_branch(self):
        from tests.test_panel import arm
        from vs.runtime import put

        keys = ["R", "open"]
        for name in keys:
            self.q.add(name, {})
            self.q.add(name + ".long", {})

        def side(k, p, w):
            if k.endswith(".long"):
                return {
                    "eval": arm(
                        0.15 if k == "open.long" else 0.0,
                        H=0.75 if k == "open.long" else 0.50,
                    )["eval"]
                }
            old = arm(fit=0.15, cov=0.1)
            new = arm(0.1, fit=0.05, cov=0.15) if k == "open" else old
            put(
                w / "sample.json",
                {"1": new, "4": new, "static": {"old": old, "new": new}},
            )
            return {}

        self.q.run(side)
        self.q.add(
            "predict",
            dict(
                kind="predict",
                h=4,
                threshold=0.03,
                online=True,
                labels={k: dict(short=k, long=k + ".long") for k in keys},
            ),
        )
        self.q.run(self.h)
        self.assertEqual(
            self.q.document("predict", "sample.json")["choices"]["step"], "open"
        )
        result = self.h(
            "loss",
            dict(
                kind="loss",
                online=True,
                predictions="predict",
                values={k: k + ".long" for k in keys},
            ),
            self.root,
        )
        self.assertEqual(result["step_guard_fail"], 1)
        self.assertEqual(result["step_wrong"], 1)

    def test_parent_and_trial_keep_legitimate_all_tie_batches(self):
        from vs.runtime import Handler
        from types import SimpleNamespace

        digest = dict(base="1", tokenizer="2", adapter=None)
        model = SimpleNamespace(digest=lambda: digest)
        q = SimpleNamespace(
            root=self.root,
            result=lambda k: dict(digest=digest),
            checkpoint=lambda: None,
        )
        h = Handler(q, dict(scope="full", data=str(self.root)))
        h.m = model
        task = dict(
            kind="train",
            online=True,
            domain="finance",
            timing="first",
            start=0,
            end=1,
            arm="R",
            rule="0",
        )

        def execute(*args, **kw):
            self.assertTrue(kw["allow_ties"])
            return self.root, [dict(informative=0, branches=192, groups=24, updated=1)]

        with (
            patch("vs.verl_job.frames_for_stage", return_value=({}, [])),
            patch("vs.verl_job.run_segment", side_effect=execute),
            patch("vs.model.model_digest", return_value="3"),
        ):
            out = h._train(
                task,
                self.root,
                11,
                SimpleNamespace(public=lambda k: None),
                dict(T=["example"]),
                None,
            )
        self.assertEqual(out["ties"], 1)
        self.assertEqual(out["effective"], 1)

    def test_coverage_and_rejection_are_distinct_after_seal(self):
        from vs.comparison import exposure

        for k in ("seal", "vote1", "vote2"):
            self.q.add(k, {"kind": "vote"})

        def decision(k, p, w):
            from vs.runtime import put

            if k != "seal":
                put(
                    w / "sample.json",
                    dict(reason="coverage" if k == "vote1" else "guard", accept=False),
                )
            return {}

        self.q.run(decision)
        for i, events in [(11, []), (23, ["vote1"]), (37, ["vote2"])]:
            self.q.add(f"finance.Open.{i}.complete", dict(events=events, arm="Open"))
        self.q.run(lambda k, p, w: dict(adopted=0, rollbacks=0))
        rows = exposure(
            self.q, dict(domain="finance", names=["R", "Open"], seeds=[11, 23, 37])
        )
        self.assertEqual(rows["abstentions"], 2)
        self.assertEqual(rows["no_nomination"], 1)
        self.assertEqual(rows["insufficient"], 1)
        self.assertEqual(rows["retained"], 1)

    def test_one_real_controller_round_including_rollback(self):
        from vs.plan import expand
        from vs.sim import LabModel
        from vs.open_rules import monitor

        def observe(*args, **kw):
            row = monitor(*args, **kw)
            row["severe_regression"] = args[0].model.n > 0
            return row

        with (
            patch(
                "vs.panel.decide", return_value={"accept": True, "reason": "accepted"}
            ),
            patch("vs.open_rules.monitor", side_effect=observe),
        ):
            self.q.run(self.h, tick=lambda: expand(self.q, scope="demo"))
        job = "finance.Open.11"
        record = self.q.result(job + ".complete")
        self.assertEqual(record["rollbacks"], 1)
        self.assertEqual(record["adopted"], 0)
        self.assertEqual(record["extra_steps"], 1)
        self.assertEqual(self.q.payload(job + ".complete")["rule"], "0")
        self.assertIsNone(self.q.payload(job + ".redo.1")["parent"])
        model = LabModel()
        model.load(
            self.q.artifacts(self.q.payload(job + ".complete")["parent"])
            / "fixture.txt"
        )
        self.assertEqual(model.n, 2)

    def test_nested_fork_resumes_only_its_temporary_lineage(self):
        from vs.runtime import Handler
        from vs.sim import Lab, LabModel
        from vs.live import fork
        from types import SimpleNamespace

        digest = dict(base="1", tokenizer="2", adapter=None)
        q = SimpleNamespace(
            root=self.root,
            result=lambda k: dict(digest=digest),
            checkpoint=lambda: None,
        )
        h = Handler(q, dict(scope="full", data=str(self.root), gpus_per_job=8))
        h._data = lambda d: (Lab, dict(T=["t"], P=list("abcd")))
        stages = []

        def engine(seed, policy=None, train=False):
            model = LabModel()
            model.digest = lambda: dict(digest, adapter=str(policy) if policy else None)
            model.close = lambda: None
            h.m = model

        h._engine = engine

        def run(cfg, stage, engine, rows, seed, start, end, base, source, **kw):
            self.assertEqual(base, stages[-1][0] if stages else None)
            self.assertEqual(start, stages[-1][1] if stages else 0)
            self.assertTrue(kw["allow_ties"])
            stages.append((stage, end))
            target = (
                stage / "checkpoints" / f"global_step_{end}" / "actor" / "huggingface"
            )
            target.mkdir(parents=True)
            return target, [
                dict(branches=192, informative=0) for _ in range(start, end)
            ]

        task = dict(
            kind="pilot_fork",
            arm="AA",
            mode="short",
            domain="finance",
            seed=101,
            timing="first",
            step=0,
            parent=None,
        )
        with (
            patch("vs.verl_job.frames_for_stage", return_value=({}, [])),
            patch("vs.verl_job.run_segment", side_effect=run),
            patch("vs.model.model_digest", side_effect=str),
            patch("vs.panel.evaluate", return_value=dict(q_exec=1, q_requests=1)),
        ):
            result = fork(h, task, self.root)
        self.assertEqual(result["n_suffix"], 192 * 16)
        self.assertEqual(result["ties"], 16)
        self.assertEqual([end for _, end in stages], [1, 2, 4, 8, 16])
        self.assertTrue(all(not path.exists() for path, _ in stages))
