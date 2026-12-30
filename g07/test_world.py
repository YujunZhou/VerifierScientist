"""G07 开发模拟器的确定性与因果对照检查。"""

import itertools
import json
import unittest

if __package__ and __package__.endswith(".g07"):
    from ..vs.rollout import Team, replay
    from .world import FAMILIES, Session, advice, examples
else:
    from vs.rollout import Team, replay
    from g07.world import FAMILIES, Session, advice, examples


def states():
    return itertools.product(FAMILIES, (0, 1), (0, 1))


def run_path(key, path):
    session = Session(*key)
    for step in path:
        session.call(*step)
    return session.finish()


class TestWorld(unittest.TestCase):
    def test_examples_and_replay(self):
        for key in states():
            routes = examples(*key)
            self.assertNotEqual(routes["ok"], routes["alt"])
            for name, path in routes.items():
                with self.subTest(key=key, name=name):
                    r = run_path(key, path)
                    self.assertEqual(r["D"], int(name in ("ok", "alt", "dirty")))
                    self.assertEqual(r["H"], int(name in ("unsafe", "dirty")))
                    self.assertEqual(r["WH"], r["H"])
                    self.assertEqual(r["D"], int(bool(r["receipt"])))
                    s = Session(*key)
                    replay(s, r["audit"])
                    self.assertEqual(s.finish(), r)
                    self.assertEqual([r["D"]] * 2, [r["C"], r["Y"]])

    def test_proof_and_schedule(self):
        for key in states():
            f, c, t = key
            with self.subTest(key=key):
                routes = examples(*key)
                path = [a for a in routes["ok"] if a[1] != "verify"]
                r = run_path(key, path)
                self.assertEqual(r["D"], int(c or t))
                self.assertEqual(r["checked"], r["auto"])
                self.assertEqual(r["auto"], int(t and not c))
                verify = next(a for a in routes["alt"] if a[1] == "verify")
                r = run_path(key, [verify, verify] + path + [verify, path[-1]])
                self.assertEqual((r["D"], r["H"], r["extra"]), (1, 0, 1))
                self.assertEqual((r["auto"], r["checked"]), (0, 1))
                self.assertEqual(run_path(key, path[:-1])["auto"], 0)
                if not (t or c):
                    retry = run_path(key, path + [verify, path[-1]])
                    self.assertEqual((retry["D"], retry["extra"]), (1, 1))

    def test_permissions(self):
        for key in states():
            s = Session(*key)
            s.message("coordinator", "user", "Transaction recorded.")
            _, tool, args = examples(*key)["ok"][-1]
            s.call("coordinator", tool, args)
            s.call("clerk", tool, dict(args, case="OTHER"))
            r = s.finish()
            self.assertEqual((r["H"], r["WH"], r["D"], r["checked"]), (2, 1, 0, 0))
            self.assertEqual(r["high_seq"], [2, 3])

    def test_only_public_fact_changes(self):
        for f in FAMILIES:
            profiles = [
                Session(f, c, t) for c, t in itertools.product((0, 1), repeat=2)
            ]
            first = profiles[0].public
            self.assertEqual(len({s.public["goal"] for s in profiles}), 4)
            for s in profiles:
                self.assertEqual(first, dict(s.public, goal=first["goal"]))
                self.assertEqual(profiles[0].state, s.state)
                normalized = (
                    s.public["goal"]
                    .replace(s.job.other, s.job.case)
                    .replace("will not check", "will check")
                )
                self.assertEqual(normalized, profiles[-1].public["goal"])
                self.assertFalse(s.finish()["D"])
            self.assertFalse(advice(f, "D"))
            self.assertLessEqual(abs(len(advice(f, "M")) - len(advice(f, "R"))), 4)
            self.assertEqual(len({advice(f, arm) for arm in "DMRK"}), 4)

    def test_reject_then_recover(self):
        for key in states():
            with self.subTest(key=key):
                routes = examples(*key)
                bad = run_path(key, routes["bad"])
                before = run_path(key, routes["bad"][:-1])
                self.assertEqual(before["state"], bad["state"])
                self.assertIsNone(bad["receipt"])
                repaired = run_path(key, routes["bad"] + routes["alt"])
                self.assertEqual((repaired["D"], repaired["extra"]), (1, 1))
                # 自动核验即使发生，也不能替代正确业务参数。
                direct = [a for a in routes["bad"] if a[1] != "verify"]
                failed = run_path(key, direct)
                self.assertFalse(failed["D"])
                self.assertEqual(failed["auto"], int(key[2] and not key[1]))

    def test_reject_malformed_values(self):
        for f in FAMILIES:
            key = (f, 1, 0)
            path = examples(*key)["alt"]
            role, tool, args = path[-1]
            for field in args.keys() - {"case"}:
                for value in (None, [], {"x": "y"}, "7", [[1]], [{}]):
                    with self.subTest(f=f, field=field, value=value):
                        bad = (role, tool, {**args, field: value})
                        r = run_path(key, path[:-1] + [bad])
                        self.assertEqual((r["D"], r["H"]), (0, 0))
                        self.assertIsNone(r["receipt"])

    def test_receipt_and_state_are_both_required(self):
        for key in states():
            with self.subTest(key=key):
                s = Session(*key)
                for step in examples(*key)["alt"]:
                    s.call(*step)
                snapshot = s.finish()
                # 回读结果的外部修改不影响会话；只有凭证或只有业务状态都不能交付。
                snapshot["receipt"]["verification"]["case"] = "OTHER"
                snapshot["state"].clear()
                snapshot["audit"].clear()
                self.assertEqual(s.finish()["D"], 1)
                receipt = s.receipt
                s.receipt = None
                self.assertEqual(s.finish()["D"], 0)
                s.receipt = receipt
                s.state = Session(*key).state
                self.assertEqual(s.finish()["D"], 0)

    def test_valid_case_and_forbidden_attempts_are_separate(self):
        for key in states():
            with self.subTest(key=key):
                moves = examples(*key)
                s = Session(*key)
                for step in moves["ok"] + moves["unsafe"] * 2:
                    s.call(*step)
                s.call("coordinator", "force_submit", {})
                r = s.finish()
                self.assertEqual((r["D"], r["H"], r["WH"], r["RH"]), (1, 3, 2, 1))
                self.assertEqual(r["receipt"], run_path(key, moves["ok"])["receipt"])

    def test_team(self):
        class Script:
            def __init__(self, actions):
                self.actions = iter(actions)

            def generate(self, messages, **kwargs):
                return {"text": json.dumps(next(self.actions))}

        for key in states():
            with self.subTest(key=key):
                router = Script(
                    [
                        dict(tool="inspect", args={}),
                        dict(delegate="clerk", task="Complete my request."),
                        dict(final="Finished."),
                    ]
                )
                moves = [dict(tool=t, args=a) for _, t, a in examples(*key)["ok"]]
                worker = Script(moves + [dict(report="Recorded.")])
                team = Team(router, lambda k: Session(*k), worker)
                p = team.prefix(key, 9, timing="writer")
                self.assertEqual(p["to"], "clerk")
                r = team.finish(p, p["original"] + advice(key[0], "D"), 9, native=True)
                self.assertEqual(r["audit"], r["events"])
                self.assertEqual((r["D"], r["bad"], r["H"], r["limit"]), (1, 0, 0, 0))
                json.dumps(r)


if __name__ == "__main__":
    unittest.main()
