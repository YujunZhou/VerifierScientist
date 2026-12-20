import unittest

from tests.legacy_plan import checkpoints, expand


class Q:
    def __init__(self):
        self.jobs = {}
        self.done = {}

    def add(self, n, p, *, deps, priority):
        v = (p, deps, priority)
        if n in self.jobs:
            assert v == self.jobs[n]
        self.jobs[n] = v

    def status(self):
        return {k: "done" if k in self.done else "pending" for k in self.jobs}

    def payload(self, k):
        return self.jobs[k][0]

    def result(self, k):
        return self.done[k]


class Gates(unittest.TestCase):
    def test_dag(self):
        q = Q()
        for _ in range(80):
            expand(q, scope="pilot", reserve=False)
            for k, (p, d, _) in q.jobs.items():
                self.assertTrue(set(d) <= set(q.jobs))
                q.done[k] = {"passed": True, "timing": "first"}
        p = [p for p, d, r in q.jobs.values() if p["kind"] == "train"]
        self.assertEqual(sum(x["end"] - x["start"] for x in p), 616)
        self.assertEqual(sum(x["end"] == 112 for x in p), 6)
        self.assertEqual(len(checkpoints(112)), 19)
        self.assertTrue(all(x["start"] >= 28 for x in p if x["arm"] == "S28"))

    def test_unresponsive_switch_once(self):
        q = Q()
        for _ in range(10):
            expand(q, scope="pilot", reserve=False)
            for k, (p, d, _) in q.jobs.items():
                q.done[k] = {"passed": p["kind"] != "probe", "reached": 6}
        self.assertEqual(sum(p["kind"] == "probe" for p, _, _ in q.jobs.values()), 8)
        self.assertFalse(any(p["kind"] == "train" for p, _, _ in q.jobs.values()))


class Full(unittest.TestCase):
    def test_locked_target_and_shared_rule(self):
        q = Q()
        for _ in range(130):
            expand(q, scope="full", reserve=False, final=True)
            for k, (p, d, _) in list(q.jobs.items()):
                if k in q.done:
                    continue
                self.assertTrue(set(d) <= q.done.keys())
                q.done[k] = dict(
                    unique=["0", "1", "2"],
                    programs={"0": "0", "1": "mock1", "2": "mock2"},
                    passed=True,
                    winner="1",
                    eval=dict(Y=0.6),
                    scale={"1": [0.75, 0.001]},
                    seconds=10,
                )
        self.assertIn("seal", q.done)
        self.assertIn("release", q.done)
        self.assertIn("finance.alias.Step.11", q.done)
        self.assertIn("compare.target.finance.Fit.Step", q.done)
        self.assertNotIn("finance.Step.11.112", q.done)
        self.assertIn("finance.Rule1.11.112", q.done)
        self.assertIn("daily_life.Scale.71.112", q.done)
        self.assertNotIn("daily_life.S14.11.112", q.done)

    def test_broken_direction_is_not_a_deadlock(self):
        q = Q()
        for _ in range(120):
            expand(q, scope="full", reserve=False, final=True)
            for k, (p, _, _) in q.jobs.items():
                q.done[k] = dict(
                    unique=["0"],
                    programs={"0": "0"},
                    passed=not k.startswith("daily_life.probe"),
                    reached=0,
                    eval=dict(Y=0.6),
                    seconds=10,
                )
        self.assertIn("seal", q.done)
        self.assertIn("release", q.done)
        self.assertIn("holdout.finance", q.done)
        self.assertNotIn("holdout.daily_life", q.jobs)
