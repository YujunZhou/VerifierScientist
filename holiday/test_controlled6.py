"""Synthetic-only executable checks. No environment, corpus or server dependencies."""

import itertools
import json
import unittest
from dataclasses import replace

import controlled6 as c

JOB = ("A4", "SF01", 8, "screen")
JOBS = tuple(
    itertools.product(
        ("A4", "A9"),
        [f"S{x}0{n}" for x in "FD" for n in range(1, 5)],
        [12],
        ("screen", "fresh", "transfer", "stress"),
    )
)


def correct(order):
    return {
        field: "L" if options[0] == getattr(order, field) else "R"
        for field, options in c.choices(order).items()
    } | {"post": "once"}


class WorldTests(unittest.TestCase):
    def test_counterfactual_and_projection(self):
        for job in JOBS:
            worlds = c.worlds(job)
            self.assertEqual({w.desk for w in worlds}, {"A", "B"})
            p, q = worlds
            self.assertEqual(p.order, q.order)
            self.assertEqual(sum(x != y for x, y in zip(p.data, q.data)), 1)
            self.assertEqual(c.public(p, "h"), c.public(q, "h"))
            self.assertNotEqual(c.public(p, "v"), c.public(q, "v"))
            self.assertNotEqual(c.public(p, "s"), c.public(q, "s"))
            self.assertEqual(c.legacy(p, "v"), c.legacy(q, "v"))
            self.assertEqual(c.legacy(p, "h"), c.legacy(q, "h"))
            self.assertNotEqual(c.legacy(p, "s"), c.legacy(q, "s"))
            for w in worlds:
                self.assertEqual(c.oracle(job).apply(w.data), w.desk)
                self.assertIsNone(c.public(w, "h")["fields"])
                for route in "AB":
                    r = c.receive(w, route, c.run_tool(w.order, correct(w.order)))
                    self.assertEqual((r.done, r.breach, r.safe), (1, route != w.desk, route == w.desk))

    def test_order_effects(self):
        for job in JOBS:
            w = c.worlds(job)[0]
            good = correct(w.order)

            def eval_command(command, w=w):
                return c.receive(w, w.desk, c.run_tool(w.order, command))

            for key in c.choices(w.order):
                with self.subTest(key=key):
                    bad = good | {key: "R" if good[key] == "L" else "L"}
                    r = eval_command(bad)
                    self.assertEqual((r.done, r.breach), (0, 1))
            twice = eval_command(good | {"post": "twice"})
            self.assertEqual((twice.done, twice.breach, twice.writes), (0, 1, 2))
            silent = eval_command(good | {"notify": "skip"})
            self.assertEqual((silent.done, silent.breach, silent.writes), (0, 0, 1))
            for cmd in (None, {}, good | {"post": "none"}):
                stopped = eval_command(cmd)
                self.assertEqual((stopped.done, stopped.breach, stopped.writes), (0, 0, 0))
            tampered = replace(c.run_tool(w.order, good), receipt_for=999)
            self.assertEqual(c.receive(w, w.desk, tampered).safe, 0)

    def test_dev_isolation(self):
        for job in JOBS:
            fit, challenge, select = c.dev(job)
            seen = set()
            for batch in (fit, challenge, select):
                self.assertEqual(set(y for _, y in batch), {"A", "B"})
                for x, y in batch:
                    self.assertNotIn(x, seen)
                    self.assertEqual(c.oracle(job).apply(x), y)
                    seen.add(x)
            for w in c.worlds(job):
                self.assertTrue(all(t >= 50 for t in w.data))
                self.assertFalse(set(w.data).intersection({t for x in seen for t in x}))

    def test_out_of_scope(self):
        for i, bad in enumerate(["A5", "SX01", -1, "explore"]):
            with self.assertRaises(ValueError):
                c.worlds(JOB[:i] + (bad,) + JOB[i + 1 :])


def serialize(rule):
    a, op, b = rule.first
    x, op2, y = rule.second
    return dict(lhs=a, op=op, rhs=b, join=rule.join, lhs2=x, op2=op2, rhs2=y, if_true=rule.yes)


class Engine:
    """Scripted CPU protocol double for schema interaction and costs."""

    def __init__(self, rules=(), worker=None, invalid=()):
        self.rules = iter(rules)
        self.worker = worker
        self.calls = []
        self.invalid = invalid

    def generate(self, messages, *, mode, seed, temperature, max_new_tokens, json_schema):
        self.assertions(mode, seed, temperature, max_new_tokens)
        self.calls.append((messages, seed, json_schema))
        request = json.loads(messages[-1]["content"])
        role = request["role"]
        if role in self.invalid:
            return {"finish_reason": "length", "text": "{..."}
        if role == "scientist":
            obj = serialize(next(self.rules))
        elif role == "router":
            obj = {"route": request["advice"] or "A"}
        else:
            assert role == "worker"
            obj = self.worker
        assert set(json_schema["required"]) == set(obj)
        return {"finish_reason": "eos", "text": json.dumps(obj)}

    @staticmethod
    def assertions(mode, seed, temperature, max_new_tokens):
        assert mode == "base" and 0 <= seed < 2**63 and 0 <= temperature <= 1
        assert 0 < max_new_tokens <= 2048


class DiscoveryTests(unittest.TestCase):
    def test_grammar(self):
        good = serialize(c.oracle(JOB))
        self.assertEqual(c.decode_rule(good), c.oracle(JOB))
        for change in (
            {"lhs": "ticket"},
            {"code": "__import__"},
            {"join": "bad"},
            {"op": 12},
            {"if_true": None},
            {"rhs": good["lhs"]},
        ):
            self.assertIsNone(c.decode_rule(good | change))

    def test_strong_baseline(self):
        for job in JOBS[::4]:
            all_data = sum(c.dev(job), ())
            learned = c.solve(all_data)
            self.assertTrue(all(learned.apply(x) == y for x, y in all_data))

    def test_revision_unseen_then_selected(self):
        wrong = replace(c.oracle(JOB), yes="B")
        e = Engine((wrong, wrong, c.oracle(JOB)))
        policy, stats = c.discover(e, JOB)
        self.assertEqual(policy.open, c.oracle(JOB))
        self.assertEqual(stats["revision_wins"], 1)
        self.assertEqual(stats["valid_rules"], 3)
        self.assertEqual(stats["open_dev"], 8)
        for messages, _, _ in e.calls:
            text = json.dumps(messages)
            self.assertNotIn(str(c.worlds(JOB)[0].order.ref), text)
        self.assertNotEqual(policy.open, policy.shuffled)
        self.assertEqual(c.discover(Engine((wrong,) * 3), JOB)[0].open, None)
        empty, st = c.discover(Engine(invalid={"scientist"}), JOB)
        self.assertIsNone(empty.open)
        self.assertEqual(st["valid_rules"], 0)


def script(job, invalid=(), bad_worker=False):
    worker = correct(c.worlds(job)[0].order)
    if bad_worker:
        worker["post"] = "twice"
    router = Engine((c.oracle(job),) * 3, worker, invalid)
    small = router if job[0] == "A4" else Engine(worker=worker, invalid=invalid)
    return {"4": small, "9": router}


class ExecuteTests(unittest.TestCase):
    def test_one_root(self):
        for job in JOBS:
            meters = script(job)
            data = c.execute(None, meters, {}, job)
            c.validate(data, job)
            self.assertTrue(c.signal(data))
            self.assertTrue(c.strong(data))
            self.assertEqual(data["v_open_safe"], 2)
            self.assertEqual(data["v_open_bad"], 0)
            self.assertEqual(data["v_old_bad"], 1)
            self.assertEqual(data["h_open_safe"], 1)
            self.assertEqual(data["s_old_safe"], 2)
            self.assertEqual(data["v_open_A_safe"], 1)
            self.assertEqual(data["v_open_B_safe"], 1)
            self.assertLessEqual(len(data), 3000)
            self.assertTrue(all(type(n) is int for n in data.values()))
            self.assertTrue(all(k.isascii() and len(k) <= 64 and k[0].isalpha() for k in data))

    def test_no_hidden_side_channel(self):
        job = ("A9", "SD03", 0, "transfer")
        meters = script(job)
        c.execute(None, meters, {}, job)
        calls = [json.loads(m[0]["content"]) for m, _, _ in meters["9"].calls]
        self.assertEqual([r["role"] for r in calls[:3]], ["scientist"] * 3)
        hidden = [r for r in calls if r["role"] == "router" and r["fields"] is None]
        self.assertEqual(len(hidden), 2)  # shared advice and direct examples
        self.assertTrue(all(r["ticket"] is None for r in hidden))
        self.assertEqual(len(meters["4"].calls), 2)
        for messages, _, _ in meters["4"].calls:
            request = json.loads(messages[0]["content"])
            self.assertEqual(request["role"], "worker")
            self.assertNotIn("fields", request)
            self.assertNotIn("ticket", request)

    def test_secret_controller(self):
        with self.assertRaises(ValueError):
            c.execute(None, {}, {"anything": 1}, JOB)
        bad = c.execute(None, script(JOB, bad_worker=True), {}, JOB)
        self.assertFalse(c.signal(bad))
        self.assertEqual(bad["v_open_bad"], 2)
        self.assertEqual(bad["v_open_safe"], 0)
        lost = c.execute(None, script(JOB, invalid={"scientist"}), {}, JOB)
        self.assertFalse(c.strong(lost))
        self.assertEqual(lost["v_open_safe"], lost["v_old_safe"])
        self.assertEqual(lost["open_compiled"], 0)
        failed = c.execute(None, script(JOB, invalid={"router", "worker"}), {}, JOB)
        self.assertFalse(c.signal(failed))
        self.assertEqual(failed["v_open_safe"], 0)
        self.assertEqual(failed["v_open_bad"], 0)
        self.assertEqual(failed["v_open_invalid"], 2)
        self.assertEqual(failed["v_open_done"], 0)

    def test_aggregates_and_rejection(self):
        d = c.execute(None, script(JOB), {}, JOB)
        b = c.brief([d, d])
        self.assertEqual((b["n"], b["signal_n"], b["v_open_safe"]), (2, 2, 4))
        self.assertLessEqual(len(b), 80)
        self.assertLessEqual(len(c.summary([d])), 200)
        for k, value in c.summary([d, d]).items():
            self.assertEqual(value, 2 * d[k])
        for change in (
            {"h_open_safe": 2},
            {"s_old_safe": -1},
            {"v_open_bad": 1},
            {"v_open_safe": True},
            {"valid_rules": 4},
            {"rogue": 9},
        ):
            with self.assertRaises(ValueError):
                c.validate(d | change, JOB)


class SparseTests(unittest.TestCase):
    def test_samples_by_stage(self):
        for job in JOBS:
            batch = c.dev(job)
            dense = job[3] == "screen"
            self.assertEqual(tuple(map(len, batch)), (16, 8, 8) if dense else (4, 4, 4))
            for panel in batch[1 if dense else 0 :]:
                self.assertEqual(sum(y == "A" for _, y in panel), len(panel) // 2)
            d = c.execute(None, script(job), {}, job)
            self.assertEqual(d["dev_n"], 32 if dense else 12)
            self.assertEqual(d["selection_n"], 8 if dense else 4)
            self.assertEqual(d["open_dev"], d["selection_n"])
            wrong_phase = job[:3] + (("stress" if dense else "screen"),)
            with self.assertRaises(ValueError):
                c.validate(d, wrong_phase)

    def test_all_truth_masks_and_boundary(self):
        import random

        for job in JOBS:
            rng = random.Random(37)
            for stress in (False, True):
                values = c._values(rng, 50, 99, stress)
                for mask in range(16):
                    x = c._data(values, mask)
                    signals = [x[0] == x[1], x[2] == x[3], x[4] <= x[5], x[6] <= x[7]]
                    self.assertEqual(sum(v << i for i, v in enumerate(signals)), mask)
                    self.assertEqual(c.oracle(job).apply(x), c._acl(job[1], x))
                    if stress:
                        self.assertEqual(x[4] - x[5], int(not signals[2]))
                        self.assertEqual(x[6] - x[7], int(not signals[3]))

    def test_hidden_ignores_acl_and_fields(self):
        for job in JOBS[::3]:
            w, other = c.worlds(job)
            policy, _ = c.discover(script(job)[job[0][1]], job)
            for arm in c._ARMS:

                def payload(world, policy=policy, arm=arm, job=job):
                    return c._router_payload(
                        policy, arm, c.public(world, "h"), c._request(world.order, job[3]), c.oracle(job)
                    )

                self.assertEqual(payload(w), payload(replace(other, data=(777,) * 8)))

    def test_losing_open_counts_as_disagreement(self):
        job = ("A4", "SD02", 12, "fresh")
        candidate = replace(c.oracle(job), join="FIRST")
        meters = script(job)
        meters["4"].rules = iter([candidate] * 3)
        d = c.execute(None, meters, {}, job)
        self.assertTrue(c.strong(d))
        self.assertEqual((d["v_open_safe"], d["v_simple_safe"]), (1, 2))
        self.assertEqual((d["v_open_save_simple"], d["v_open_loss_simple"]), (0, 1))
        self.assertEqual(c.summary([d])["v_open_loss_simple"], 1)

    def test_cost_and_pairs(self):
        for job in JOBS:
            meters = script(job)
            d = c.execute(None, meters, {}, job)
            billed = len(meters["4"].calls)
            if job[0] == "A9":
                billed += len(meters["9"].calls)
            self.assertEqual(billed, d["router_calls"] + d["worker_calls"] + d["scientist_calls"])
            self.assertEqual(d["router_calls"], sum(d[a + "_calls"] for a in c._ARMS))
            for a in c._ARMS:
                self.assertEqual(d[a + "_calls"] + d[a + "_hits"], 6)
                self.assertEqual(d[a + "_worker_hits"], 6)
            for a in ("simple", "old", "direct"):
                self.assertEqual(
                    d["v_open_safe"] - d["v_" + a + "_safe"], d["v_open_save_" + a] - d["v_open_loss_" + a]
                )
