"""Use the real split, environment, discovery, slot ordering and anonymous reports."""

from types import SimpleNamespace
import unittest
from collections import Counter
from g11.test_panel import Script
from . import plan as q, evaluate, report, scientist


class Fake:
    def __init__(self):
        self.calls = 0

    def generate(self, messages, **opts):
        sys, user = [x["content"] for x in messages]
        if sys.startswith(scientist.SYSTEM):
            text = '{"policy":"Use current receipts and check the exact request."}'
        elif sys.startswith("Predict which guidance"):
            text = "R"
        else:
            self.calls += 1
            return Script().generate(messages, **opts)
        return dict(prompt_ids=[7], generated_ids=[12], finish_reason="eos", text=text)


class Integration(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(q.audit()["cases"], 1560)
        for f in range(4):
            self.assertEqual(len(q.schedule(f)), 384)
            for s in q.p.SOURCES:
                groups = Counter(q.src(k) for k in q.schedule(f))
                self.assertGreater(groups[s], 0)
        self.assertEqual(q.p.CHECK, ("ok", "bad", "risk", "wrisk", "score"))

    def test_actual_panel(self):
        team = Fake()
        models = SimpleNamespace(actor=team, worker=team, small=team, large=team)
        f, s, m = 0, "4", q.CANDIDATES[0]
        ref = evaluate.base(s, f, models)
        self.assertEqual(set(ref["learned"]), set(q.p.SOURCES))
        hints = evaluate.hints_for(m, ref)
        self.assertTrue(all(hints.values()))
        result = evaluate.attach(evaluate.trained(s, f, models, hints), m, ref)
        self.assertEqual(result["views"]["pick"], ref["views"]["review"])
        self.assertEqual(result["views"]["bare"], ref["views"]["main"])
        self.assertEqual(result["views"]["main"], result["views"]["revised"])
        self.assertEqual(len(result["views"]["main"]), 2 * len(q.test_keys(f)))
        meta = dict(version="a" * 16, batch="b" * 32, n=25)
        receipts = {q.name(s, f, "base"): ref, q.name(s, f, m): result}
        txt = report.render(meta, q.jobs(), receipts, "running")
        self.assertNotIn("current receipts", txt)
        self.assertIn("done=2/80", report.check_text(txt.encode(), meta["version"]))

    def test_all_invalid(self):
        from unittest.mock import patch
        from . import __main__ as cli

        job = next(j for j in q.jobs() if j["method"] == "minimal")
        ref = dict(
            learned={s: dict(policies={"minimal": ""}) for s in q.p.SOURCES},
            counts={"minimal": {}},
            views=dict(draft=[], revised_minimal=[], pick_minimal=[], x_minimal=[]),
        )
        fallback = dict(views={"main": [1]})
        with (
            patch.object(cli.fleet, "result", side_effect=[ref, fallback]),
            patch.object(cli.train, "trained") as call,
        ):
            result = cli.dispatch(job, None, None, None)
            call.assert_not_called()
        self.assertEqual(result["views"]["main"], [1])
        self.assertEqual(result["cost"]["shared_grpo"], 1)
