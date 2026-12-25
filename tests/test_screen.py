from collections import Counter
import unittest
from tests.test_plan import Q
from tests.test_panel import arm
from tests.test_analysis import panel
from vs import screen, live
from vs.analysis import analyze
from vs.comparison import validate_panel


def replay(mode, seed=11, arms=screen.ARMS, blocked=()):
    q = Q()
    for _ in range(100):
        screen.expand(q, seed, arms, 4352)
        pending = set(q.jobs) - q.done.keys()
        if not pending:
            break
        for name in sorted(pending):
            p, deps, _ = q.jobs[name]
            assert set(deps) <= q.done.keys()
            t = p["kind"]
            r = dict(
                passed=True,
                reached=8,
                digest={"id": name},
                seconds=1,
                ready=p.get("domain") not in blocked,
            )
            if t == "lock":
                r.update(
                    B=16,
                    N=64,
                    h=4,
                    screen=True,
                    noise=1e-6,
                    threshold=0.03,
                    default="Step",
                )
            if t == "search":
                r.update(candidate=None if mode == "empty" else name)
            if t == "vote":
                r.update(accept=mode in ("accept", "rollback"))
            if t == "monitor":
                r.update(rollback=mode == "rollback")
            q.done[name] = r
    else:
        raise AssertionError("screen never stops")
    c = Counter()
    for name, (p, deps, _) in q.jobs.items():
        t = p["kind"]
        if t == "train":
            c["redo" if p.get("replay") else "main"] += p["end"] - p["start"]
        if t == "pilot_fork":
            c["noise"] += live._fork_task(p)[1][-1]
        if t == "branch" and p["side"] != "static":
            c["trial"] += live._fork_task(p)[1][-1]
    return q, c


class Screen(unittest.TestCase):
    def test_cost_and_seal(self):
        for case, n in (
            ("empty", 544),
            ("reject", 640),
            ("accept", 640),
            ("rollback", 928),
        ):
            q, c = replay(case)
            self.assertEqual(sum(c.values()), n)
            self.assertEqual(c["main"], 512)
            self.assertEqual(c["noise"], 32)
            self.assertIn("release", q.done)
            self.assertNotIn("incomplete", q.done)
            self.assertEqual(
                {p["seed"] for p, _, _ in q.jobs.values() if "seed" in p}, {11}
            )
            for p, deps, _ in q.jobs.values():
                self.assertNotIn(
                    p["kind"], ("holdout", "external", "fork_panel", "expense")
                )
                self.assertNotEqual(p.get("split"), "target")
                if p["kind"] == "eval":
                    self.assertIn("seal", deps)
                if p["kind"] == "compare":
                    self.assertEqual(p["seeds"], [11])
            self.assertIn("compare.V.finance.Enhanced.Open", q.done)
            self.assertIn("compare.V.daily_life.Static.Open", q.done)
            self.assertEqual(
                sum(p["kind"] == "finish" for p, _, _ in q.jobs.values()), 8
            )

    def test_stop_or_repeat(self):
        q, c = replay("empty", blocked=screen.DOMAINS)
        self.assertIn("incomplete", q.done)
        self.assertFalse(c)
        q, c = replay("empty", blocked=("finance",))
        self.assertIn("release", q.done)
        self.assertEqual(sum(c.values()), 272)
        self.assertNotIn("finance", q.payload("seal")["roster"])
        for seed in (23, 37):
            q, c = replay("accept", seed, screen.ARMS[:3])
            self.assertEqual(c["main"], 384)
            self.assertNotIn("compare.V.finance.Static.Open", q.done)
            self.assertIn("release", q.done)
        for seed in (0, 53, 71, 101):
            with self.assertRaises(ValueError):
                screen.validate(seed, screen.ARMS)

    def test_single_seed_remains_descriptive(self):
        x, y, f = panel()
        for t in (x, y):
            validate_panel({"11": t["11"]}, dict.fromkeys(f, True), 8, roster=(11,))
            with self.assertRaises(ValueError):
                validate_panel({"11": t["11"]}, dict.fromkeys(f, True), 8, roster=(23,))
        r = analyze({"11": x["11"]}, {"11": y["11"]}, f, n=50)
        self.assertEqual(r["joint_assessment"], "uncertain")

    def test_calibration_guard(self):
        q, _ = replay("empty")
        p = q.payload("finance.lock")
        docs = {p["survey"]: dict(reachable=[1, 2], all_families=[1, 2])}
        for key in p["states"]:
            tp = q.payload(key)
            docs[key] = [[1, 2]] * (tp["end"] - tp["start"])
        for key in p["measures"].values():
            docs[key] = dict(
                actual=arm(),
                noise={"noise": 0.01},
                static={"AA": dict(old=arm(), new=arm(), shuffle=arm())},
            )
        for x, y in p["pairs"].values():
            docs[x], docs[y] = {"4": arm()}, {"4": arm(0.08)}
        q.document = lambda k, f: docs[k]
        result = screen.lock(q, p)
        self.assertTrue(result["ready"])
        self.assertGreaterEqual(result["threshold"], 0.079)
        for x, y in p["pairs"].values():
            docs[x], docs[y] = {"4": arm(hit=2)}, {"4": arm(hit=2)}
        self.assertEqual(screen.lock(q, p)["reason"], "null_coverage")
