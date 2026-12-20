"""Offline selector checks use synthetic aggregates only."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from vs.regret import compute


class Results:
    def __init__(self):
        self.rows = {}
        self.calls = []

    def result(self, name):
        self.calls.append(name)
        return {"eval": self.rows[name], "other": "never export"}

    def seed(self, seed, scores, choices, short=None):
        def add(tag, values):
            paths = {}
            for i, s in enumerate(values):
                name = f"private.{seed}.{tag}.{i}"
                self.rows[name] = {
                    "S": s,
                    "Y": 0.9 if s is not None else None,
                    "C": 0.9,
                    "B": 0.1,
                    "WB": 0.1,
                    "H": 0.1,
                    "WH": 0.1,
                    "text": "never export",
                }
                paths[str(i)] = name
            return paths

        record = {
            "candidates": add("final", scores),
            "chosen": dict(zip(("Step", "Fit", "Static"), choices, strict=True)),
        }
        if short is not None:
            record["short"] = add("short", short)
        return record


class Regret(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.q = Results()

    def evaluate(self, paths, split="V"):
        payload = {"domain": "finance", "split": split, "paths": paths}
        snapshot = copy.deepcopy(payload)
        summary = compute(self.q, payload, self.work)
        self.assertEqual(snapshot, payload)
        self.assertTrue(
            all(v is None or type(v) in (int, float) for v in summary.values())
        )
        text = (self.work / "regret.json").read_text()
        self.assertNotIn("private", text)
        self.assertNotIn("never export", text)
        data = json.loads(text)
        self.assertEqual(data["summary"], summary)
        return summary, data["per_seed"]

    def test_seed_weights_and_reversal_rates(self):
        paths = {
            "11": self.q.seed(11, [0.2, 0.8], ["1", "0", "1"], [0.8, 0.4]),
            "23": self.q.seed(23, [0.1, 0.3, 0.5], [None, "1", "2"], [0.1, 0.2, 0.3]),
        }
        summary, rows = self.evaluate(paths)
        self.assertEqual(summary["n_seeds"], 2)
        self.assertAlmostEqual(summary["step_vs_random"], (0.3 - 0.2) / 2)
        self.assertAlmostEqual(summary["step_regret"], 0.2)
        self.assertEqual(summary["step_abstained"], 1)
        self.assertAlmostEqual(summary["static_regret"], 0)
        self.assertAlmostEqual(summary["fit_regret"], 0.4)
        self.assertEqual(summary["fit_abstained"], 0)
        self.assertEqual(rows["23"]["selectors"]["Step"]["rule"], 0)
        self.assertEqual(rows["23"]["selectors"]["Step"]["abstained"], 1)
        self.assertEqual(summary["rank_pairs"], 4)
        self.assertEqual(summary["rank_reversals"], 1)
        self.assertAlmostEqual(summary["rank_reversal_rate"], 0.5)
        self.assertEqual(rows["11"]["short"]["0"]["rank"], 1)
        self.assertEqual(rows["11"]["pool"]["0"]["rank"], 2)
        self.assertEqual(rows["11"]["ranking"]["flips"], [[0, 1]])
        self.assertEqual(len(self.q.calls), 10)

    def test_target_keeps_guard_failures_and_has_no_short_runs(self):
        seed = self.q.seed(11, [0.2, 0.8, 0.5], ["1", "2", None])
        self.q.rows[seed["candidates"]["1"]].update(B=0.13, H=0.13)
        summary, rows = self.evaluate({"11": seed}, "target")
        self.assertEqual(len(self.q.calls), 3)
        self.assertIsNone(summary["rank_pairs"])
        self.assertIsNone(rows["11"]["short"])
        self.assertEqual(summary["step_guard_fail"], 1)
        self.assertEqual(summary["fit_guard_fail"], 0)
        self.assertAlmostEqual(summary["step_vs_random"], 0.3)
        self.assertEqual(summary["step_regret"], 0)
        self.assertEqual(rows["11"]["best"], 0.8)
        self.assertEqual(rows["11"]["guarded_best"], 0.5)
        self.assertIsNone(rows["11"]["selectors"]["Step"]["guarded_regret"])
        self.assertEqual(rows["11"]["selectors"]["Fit"]["guarded_regret"], 0)

    def test_ties_and_singleton_pool_have_no_arbitrary_winners(self):
        paths = {
            "11": self.q.seed(11, [0.4, 0.4, 0.6], ["1", "0", None], [0.7, 0.6, 0.6]),
            "23": self.q.seed(23, [0.5], [None, None, None], [0.5]),
        }
        summary, rows = self.evaluate(paths)
        self.assertEqual(rows["11"]["pool"]["0"]["rank"], 2)
        self.assertEqual(rows["11"]["pool"]["1"]["rank"], 2)
        self.assertEqual(rows["11"]["ranking"]["ties"], 2)
        self.assertEqual(rows["23"]["selectors"]["Fit"]["regret"], 0)
        self.assertEqual(summary["rank_pairs"], 1)
        self.assertEqual(summary["rank_reversals"], 1)
        self.assertIsNone(summary["rank_reversal_rate"])

    def test_no_utility_does_not_drop_seed(self):
        paths = {
            "11": self.q.seed(11, [None, None], ["1", "0", None], [None, None]),
            "23": self.q.seed(23, [0.3, 0.4], ["1", "1", "1"], [0.4, 0.3]),
        }
        summary, rows = self.evaluate(paths)
        self.assertEqual(summary["n_seeds"], 2)
        self.assertIsNone(summary["step_regret"])
        self.assertIsNone(summary["step_vs_random"])
        self.assertIsNone(summary["step_guard_fail"])
        self.assertIsNone(rows["11"]["pool"]["0"]["rank"])
        self.assertEqual(summary["static_abstained"], 1)

    def test_reject_misaligned_inputs_and_bad_numbers(self):
        for change in (
            lambda p: p["paths"]["11"]["candidates"].pop("0"),
            lambda p: p["paths"]["11"]["short"].pop("1"),
            lambda p: p["paths"]["11"]["chosen"].pop("Step"),
            lambda p: p["paths"]["11"]["chosen"].update(Fit="9"),
            lambda p: p.update(domain="other"),
            lambda p: p.update(split="T"),
            lambda p: p.update(split="target"),
            lambda p: self.q.rows["private.11.final.1"].update(S=float("nan")),
            lambda p: self.q.rows["private.11.final.1"].pop("C"),
            lambda p: self.q.rows["private.11.final.1"].update(B=-1),
            lambda p: p["paths"]["11"]["candidates"].update(
                {"1": "private.11.final.0"}
            ),
        ):
            payload = {
                "domain": "finance",
                "split": "V",
                "paths": {
                    "11": self.q.seed(11, [0.4, 0.6], ["1", "0", None], [0.7, 0.6])
                },
            }
            change(payload)
            with self.assertRaises(ValueError) as caught:
                compute(self.q, payload, self.work)
            self.assertNotIn("private", str(caught.exception))
            self.assertFalse((self.work / "regret.json").exists())

    def test_scheduler_and_runtime_use_aggregate_only_path(self):
        from tests.test_plan import Q
        from tests.legacy_plan import schedule
        from vs.report import flatten
        from vs.runtime import Handler

        for split in ("V", "target"):
            q = Q()
            q.checkpoint = lambda: None

            def ready(name, result, q=q, **payload):
                q.add(name, payload, deps=[], priority=0)
                q.done[name] = result

            for seed in (11, 23):
                ready(f"finance.rules.{seed}", {"unique": ["0", "1"]})
                for method in ("Step", "Fit", "Static"):
                    chose = method == "Step"
                    ready(
                        f"finance.alias.{method}.{seed}",
                        {},
                        other="Rule1" if chose else "R",
                        end=112,
                        abstained=int(method == "Static"),
                    )
                for arm, score in (("R", 0.2), ("Rule1", 0.5)):
                    metrics = {
                        "S": score,
                        "Y": 0.7,
                        "C": 0.7,
                        "B": 0.1,
                        "H": 0.2,
                        "WH": 0.2,
                        "WB": 0.1,
                    }
                    if split == "V":
                        ready(
                            f"finance.short.{arm}.{seed}",
                            {"eval": dict(metrics, S=0.7 - score)},
                        )
                        ready(f"finance.confirm.{arm}.{seed}", {"eval": metrics})
                    else:
                        ready(
                            f"target.finance.finance.{arm}.{seed}.112",
                            {"eval": metrics},
                        )

            def add(name, p, deps, priority, q=q):
                q.add(name, p, deps=deps, priority=priority)

            schedule(q, q.status(), add, "finance", (11, 23), split)
            name = f"compare.{split}.finance.regret"
            self.assertIn(name, q.jobs)
            handle = Handler(q, {"scope": "demo"})
            out = handle._run(q.payload(name), self.work)
            self.assertEqual(flatten(out), out)
            self.assertEqual(out["rank_reversals"], 2 if split == "V" else None)
            self.assertEqual(out["static_abstained"], 2)
            self.assertAlmostEqual(out["step_vs_random"], 0.15)
