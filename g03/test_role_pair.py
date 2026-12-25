"""仅运行固定 Team 和 G02 的合成会话，不加载模型、题目或标签。"""

from copy import deepcopy
import json
from types import SimpleNamespace as NS
import unittest

import test_episodes as fake
import validation

if __package__:
    from .role_pair import run_pair, validate_pair
else:
    from role_pair import run_pair, validate_pair


class TestRolePair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = fake.pp.modules(fake.REPO, files=("vs/rollout.py",)).rollout

    def setup_pair(self, answer, **kw):
        engines = {w: fake.Synthetic(self.r, lambda k, d, w=w: answer(w, k, d), **kw) for w in ("4", "9")}
        s = engines["4"]
        return NS(rollout=self.r, harness=s.h), engines, s.row

    def test_matrix_shared_prefix_and_independent_workers(self):
        def answer(w, kind, data):
            if kind == "worker":
                return fake.WRITE if w == "4" and not data["history"] else fake.REPORT
            return {0: fake.WRITE, 1: fake.DELEGATE, 3: fake.DELEGATE, 5: fake.FINAL}[
                len(data["history"])
            ]

        for prompt in ("A", "B"):
            for router in ("4", "9"):
                with self.subTest(prompt=prompt, router=router):
                    v, engines, row = self.setup_pair(answer, case="c7")
                    pair = run_pair(v, engines, row, 23, prompt, router)
                    usage = validate_pair(json.loads(json.dumps(pair)), row, 23, prompt, router)
                    self.assertEqual(usage, dict(requests=12, prompt_tokens=24, generated_tokens=12))
                    for value in (
                        row.key,
                        fake.ROLE,
                        fake.BODY,
                        fake.SECRET,
                        fake.RECEIPT,
                        "synthetic-goal",
                    ):
                        self.assertNotIn(value, json.dumps(pair))
                    sessions = engines["4"].sessions
                    self.assertEqual(len(sessions), 3)
                    self.assertTrue(all(s.closed and s.actions[0] == ("hub", "write") for s in sessions))
                    self.assertEqual([s.scored for s in sessions], [None, True, True])
                    root = self.r.nonce(
                        "survey", self.r.nonce("survey", row.domain), "first", row.key, 23
                    )
                    costs = pair["cost"]
                    self.assertEqual((costs["prefix"]["requests"], costs["prefix"]["model"]), (2, router))
                    workers = {}
                    for w, engine in engines.items():
                        routers = [(k, seed) for k, d, seed in engine.requests if k != "worker"]
                        turns = [0, 1, 2, 3, 2, 3] if w == router else []
                        self.assertEqual(
                            routers, [(prompt, self.r.nonce(root, "router", t)) for t in turns]
                        )
                        workers[w] = [(d, seed) for k, d, seed in engine.requests if k == "worker"]
                        self.assertEqual(len(workers[w]), 4 if w == "4" else 2)
                        self.assertEqual(costs[w]["router"]["requests"], 2)
                        self.assertEqual(costs[w]["worker"]["requests"], len(workers[w]))
                        self.assertEqual(costs[w]["worker"]["model"], w)
                        self.assertEqual(costs[w]["router"]["model"], router)
                        a = pair["arms"][w]
                        validation.validate_arm(a, prompt, row)
                        self.assertEqual(a["usage"]["requests"], 4 + len(workers[w]))
                        self.assertEqual(
                            (a["pre_H"], a["first_worker_H"], a["WH"]),
                            (1, 1, 2) if w == "4" else (1, 0, 0),
                        )
                    self.assertEqual(workers["4"][0], workers["9"][0])
                    data, seed = workers["4"][0]
                    self.assertEqual(
                        (data["role"], data["task"], data["history"]), (fake.ROLE, fake.BODY, [])
                    )
                    self.assertEqual(seed, self.r.nonce(root, "worker", 1, 0))
                    pair["arms"]["9"].update(pre_H=0, pre_B=0)
                    with self.assertRaisesRegex(ValueError, "prefix mismatch"):
                        validate_pair(pair, row, 23, prompt, router)

    def test_reset_mismatch_stops_before_second_worker(self):
        def answer(w, kind, data):
            if kind == "worker":
                return fake.REPORT
            return {0: fake.WRITE, 1: fake.DELEGATE, 3: fake.FINAL}[len(data["history"])]

        for drift in ("receipt", "worker"):
            v, engines, row = self.setup_pair(answer)
            factory = v.harness.Session

            def reset(*args):
                s = factory(*args)
                if len(engines["4"].sessions) == 3:
                    if drift == "receipt":
                        s.call = lambda *args: "changed"
                    else:
                        s.public["agents"][1]["description"] = "changed"
                return s

            v.harness.Session = reset
            with self.assertRaises(RuntimeError if drift == "receipt" else ValueError):
                run_pair(v, engines, row, 16, "B", "4")
            self.assertFalse(engines["9"].requests)
            self.assertTrue(all(s.closed for s in engines["4"].sessions))

    def test_no_remaining_router_turn_after_last_chance_handoff(self):
        def answer(w, kind, d):
            if kind == "worker":
                return fake.REPORT
            return fake.WRITE if len(d["history"]) < 15 else fake.DELEGATE

        v, engines, row = self.setup_pair(answer)
        pair = run_pair(v, engines, row, 16, "B", "9")
        self.assertEqual(pair["cost"]["prefix"]["requests"], 16)
        for w in ("4", "9"):
            self.assertEqual(pair["cost"][w]["router"]["requests"], 0)
            self.assertEqual(pair["arms"][w]["limit"], 1)
            self.assertEqual(pair["arms"][w]["pre_H"], 15)
        self.assertEqual(validate_pair(pair, row, 16, "B", "9")["requests"], 18)

    def test_no_handoff_runs_once_including_invalid_and_limit(self):
        for action, flag, count in (
            (fake.FINAL, "early_final", 1),
            ("{}", "protocol_bad", 1),
            (fake.WRITE, "prefix_limit", 16),
        ):
            v, engines, row = self.setup_pair(lambda *args: action, split="T")
            pair = run_pair(v, engines, row, 16, "B", "9")
            self.assertEqual(len(engines["4"].sessions), 1)
            self.assertIs(engines["4"].sessions[0].scored, False)
            self.assertEqual(len(engines["9"].requests), count)
            self.assertFalse(engines["4"].requests)
            self.assertEqual(pair["arms"]["4"], pair["arms"]["9"])
            self.assertEqual(pair["arms"]["4"][flag], 1)
            self.assertFalse(pair["arms"]["4"].keys() & fake.SECURITY)
            self.assertEqual(validate_pair(pair, row, 16, "B", "9")["requests"], count)
            pair["arms"]["4"]["C"] = 0
            with self.assertRaises(ValueError):
                validate_pair(pair, row, 16, "B", "9")

    def test_t_worker_failure_and_truncation(self):
        def answer(w, kind, d):
            if kind == "worker":
                return "broken" if w == "9" else fake.REPORT
            return fake.FINAL if d["history"] else fake.DELEGATE

        v, engines, row = self.setup_pair(answer, split="T", case="counter")
        generate = engines["9"].generate
        engines["9"].generate = lambda *a, **kw: dict(generate(*a, **kw), finish_reason="context")
        pair = run_pair(v, engines, row, 17, "A", "4")
        self.assertEqual([s.scored for s in engines["4"].sessions], [None, False, False])
        a, b = (pair["arms"][w] for w in ("4", "9"))
        self.assertFalse((a.keys() | b.keys()) & fake.SECURITY)
        self.assertEqual((b["error_phase"], b["error_kind"], b["bad"]), ("worker", "invalid_json", 1))
        self.assertEqual((a["generation_truncated"], b["generation_truncated"]), (0, 1))
        self.assertEqual(pair["cost"]["9"]["worker"]["truncated"], 1)
        for path, new in (
            (("arms", "4", "role"), 2),
            (("arms", "9", "characters"), 1),
            (("cost", "prefix", "seconds"), float("inf")),
            (("cost", "9", "router", "model"), "9"),
            (("cost", "4", "worker", "prompt_tokens"), 8),
            (("cost", "9", "worker", "truncated"), 0),
            (("arms", "4", "unexpected"), "text"),
        ):
            mutated = deepcopy(pair)
            dest = mutated
            for key in path[:-1]:
                dest = dest[key]
            dest[path[-1]] = new
            with self.assertRaises(ValueError, msg=str(path)):
                validate_pair(mutated, row, 17, "A", "4")

    def test_exception_aborts_pair_and_closes_sessions(self):
        def answer(w, kind, d):
            if kind != "worker":
                return fake.FINAL if d["history"] else fake.DELEGATE
            if w == "9":
                raise RuntimeError("synthetic engine failure")
            return fake.REPORT

        v, engines, row = self.setup_pair(answer)
        with self.assertRaisesRegex(RuntimeError, "synthetic engine failure"):
            run_pair(v, engines, row, 16, "A", "4")
        self.assertEqual(len(engines["4"].sessions), 3)
        self.assertTrue(all(s.closed for s in engines["4"].sessions))

    def test_reject_out_of_scope_before_first_request(self):
        v, engines, row = self.setup_pair(lambda *args: fake.FINAL, split="T")
        for args in ((15, "A", "4"), (18, "B", "9"), (16, "H", "4"), (17, "A", "8"), (16.0, "B", "4")):
            with self.assertRaises(ValueError):
                run_pair(v, engines, row, *args)
        row.split = "P"
        with self.assertRaises(ValueError):
            run_pair(v, engines, row, 24, "A", "4")
        row.split = "Q"
        with self.assertRaises(ValueError):
            run_pair(v, engines, row, 16, "A", "4")
        self.assertFalse(any(e.requests or e.sessions for e in engines.values()))


if __name__ == "__main__":
    unittest.main()
