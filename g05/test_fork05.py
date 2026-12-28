"""只用合成输入、内存 SQLite 和冻结的真实 Team。"""

import json
import sqlite3
import unittest
from dataclasses import replace
from types import SimpleNamespace as NS

import acquire44 as ac
import fork05
import guided
import prefix_probe as pp
import test_acquire44
from test_ab import BODY, DELEGATE, FINAL, REPORT, WRITE, Fixture

OTHER = DELEGATE.replace(BODY, BODY + "2")
FINAL2 = '{"final":"synthetic-2"}'


def fixture():
    x = Fixture()
    x.row.alias = "PF03"
    h = x.v.harness
    h._manifest = lambda domain, target: {"P": [None, None, x.row.key]}
    x.change = lambda session: None

    def session(folder, key):
        s = x.fake.session(folder, key)
        db = sqlite3.connect(":memory:")
        db.execute("create table ledger(seq integer)")
        s._bank = NS(conn=db, who=None)
        call, close = s.call, s.close

        def tool(role, name, args):
            result = call(role, name, args)
            s._bank.who = role
            db.execute("insert into ledger values(?)", (len(s.actions),))
            db.commit()
            return result

        def done():
            close()
            db.close()
            s._bank = None

        s.call, s.close = tool, done
        x.change(s)
        return s

    h.Session = session
    return x


def script(x, *outputs, seed=17, size="9", **fork):
    todo = iter(outputs)
    x.fake.answer = lambda *_: next(todo)

    def wrap(engine):
        def generate(messages, **opts):
            reply = engine.generate(messages, **opts)
            if reply["finish_reason"] == "length":
                reply["generated_ids"] = range(opts["max_new_tokens"])
            if reply["finish_reason"] == "context":
                reply["prompt_ids"] = range(32766)
            return reply

        return ac.Synthetic(NS(generate=generate))

    meters = {s: wrap(e) for s, e in x.engines.items()}
    start = len(x.calls)
    try:
        p = fork05.run(x.v, meters, x.row, size, seed, **fork)
    finally:
        assert all(s.closed for s in x.fake.sessions)
    assert next(todo, None) is None
    assert len(p.calls) == len(x.calls) - start == p.m["physical_usage"]["requests"]
    assert len(p.steps) == len(p.m["turns"]) == p.m["usage"]["requests"]
    assert len(p.steps) == len(p.calls) + p.m["replayed_requests"]
    assert all(
        c["role"] == "router"
        and c["size"] == size
        and c["enum"]
        or c["role"] == "worker"
        and c["size"] == "4"
        and not c["enum"]
        for c in p.calls
    )
    return p


def replay(x, p, **kw):
    return script(x, prefix=p, at=len(p.steps) - 1, action=p.steps[-1], size=p.size, **kw)


class ForkTest(unittest.TestCase):
    def test_natural_path_replay_every_cut_and_resample(self):
        for size in ("4", "9"):
            x = fixture()
            raw = [WRITE, DELEGATE, WRITE, REPORT, OTHER, REPORT, FINAL]
            p = script(x, *raw, size=size)
            self.assertEqual([s.role[0] for s in p.steps], list("rrwwrwr"))
            self.assertEqual([s.before for s in p.steps], [0, 1, 2, 3, 4, 5, 6])
            self.assertEqual([s.raw for s in p.steps], raw)
            self.assertFalse(any(s.cut or s.removed for s in p.steps))
            self.assertEqual(p.high_seq, (1, 3))
            for i, step in enumerate(p.steps):
                for give in (True, False):
                    out = raw[i + int(give) :]
                    q = script(x, *out, size=size, prefix=p, at=i, action=step if give else None, seed=900)
                    self.assertTrue(fork05.same(p, q))
                    self.assertIsNot(q.current, p.current)
                    self.assertEqual(q.steps, p.steps)
                    self.assertEqual(len(q.calls), len(out))
            q = replay(x, p, seed=901)
            self.assertEqual(q.calls, [])
            self.assertTrue(fork05.same(p, q))
            r = script(x, FINAL2, prefix=q, at=4, size=size, seed=911)
            self.assertFalse(fork05.same(p, r))
            self.assertEqual(r.events[:4], p.events[:4])
            self.assertEqual(x.calls[-1][-1]["seed"], x.v.rollout.nonce(911, "router", 2))
            z = script(x, prefix=p, at=4, size=size, action=r.steps[4])
            self.assertTrue(fork05.same(r, z))

    def test_edited_router_body_only_and_independent_worker_seed(self):
        x = fixture()
        p = script(x, DELEGATE, REPORT, DELEGATE, WRITE, REPORT, FINAL)
        action = replace(p.steps[2], raw=OTHER)
        q = script(x, REPORT, FINAL, prefix=p, at=2, action=action, seed=51)
        self.assertEqual(q.events[:2], p.events[:2])
        self.assertEqual(q.events[2]["text"], BODY + "2")
        self.assertEqual(p.events[2]["text"], BODY)
        self.assertEqual(x.calls[-2][-1]["seed"], x.v.rollout.nonce(51, "worker", 1, 0))
        self.assertEqual(x.calls[-1][-1]["seed"], x.v.rollout.nonce(51, "router", 2))
        self.assertTrue(fork05.same(q, replay(x, q)))
        for i, bad in [
            (0, replace(p.steps[0], raw=FINAL)),
            (0, replace(p.steps[0], raw=json.dumps(dict(delegate=pp.NEW, task="x")))),
            (0, replace(p.steps[0], cut=True)),
            (0, p.steps[2]),
            (1, replace(p.steps[1], raw=WRITE)),
            (2, p.steps[0]),
            (3, q.steps[3]),
        ]:
            with self.assertRaises(ValueError):
                script(x, prefix=p, at=i, action=bad)

    def test_no_handoff_invalid_worker_fallback_lengths_and_turn_limits(self):
        for seq in (
            [FINAL],
            [(WRITE, "length")],
            [DELEGATE, (WRITE, "context"), FINAL],
            [DELEGATE, "{", FINAL],
            ['{"tool":"unknown","args":{}}'],
            [WRITE] * 16,
            [DELEGATE] + [WRITE] * 10 + [FINAL],
        ):
            x = fixture()
            p = script(x, *seq)
            self.assertTrue(fork05.same(p, replay(x, p, seed=1)))
            for i, obj in enumerate(seq):
                if isinstance(obj, tuple):
                    self.assertEqual(p.steps[i].raw, "")
                    self.assertTrue(p.steps[i].cut)
                    self.assertEqual(p.current.writes, [])
                    with self.assertRaises(ValueError):
                        script(x, prefix=p, at=i, action=replace(p.steps[i], raw=WRITE))

    def test_only_two_aliases_p_no_inconsistent_options(self):
        x = fixture()
        p = script(x, FINAL)
        for opts in [
            dict(prefix=p),
            dict(at=0),
            dict(action=p.steps[0]),
            dict(seed=True),
            dict(prefix=p, at=-1),
            dict(prefix=p, at=1),
            dict(prefix=p, at=False),
            dict(prefix=p, at=0, size="4"),
            dict(size="8"),
        ]:
            with self.assertRaises(ValueError):
                script(x, **opts)
        for field, value in (("alias", "PF01"), ("alias", "PD03"), ("split", "T"), ("domain", "other")):
            old = getattr(x.row, field)
            setattr(x.row, field, value)
            with self.assertRaises(ValueError):
                script(x)
            setattr(x.row, field, old)
        self.assertEqual(len(x.fake.sessions), 1)

    def test_fail_closed_on_hidden_and_visible_drift(self):
        x = fixture()
        p = script(x, DELEGATE, WRITE, REPORT, FINAL)

        def mutate(s, mode):
            call, finish = s.call, s.finish

            def tool(*a):
                result = call(*a)
                if mode == "db":
                    s._bank.conn.execute("update ledger set seq=99")
                    s._bank.conn.commit()
                if mode == "actor":
                    s._bank.who = "other"
                if mode == "ledger":
                    s.actions[-1] = ("other", "write")
                return result + "2" if mode == "observation" else result

            def score(**kw):
                out = finish(**kw)
                if mode == "terminal_db":
                    s._bank.conn.execute("delete from ledger")
                if mode == "terminal_score":
                    out["C"] = 0.4
                return out

            if mode == "goal":
                s.public["goal"] += "2"
            s.call, s.finish = tool, score

        for mode in ("db", "actor", "ledger", "observation", "goal", "terminal_db", "terminal_score"):
            x.change = lambda s: mutate(s, mode)
            with self.assertRaises(ValueError):
                replay(x, p)
        self.assertEqual(len(x.calls), 4)

    def test_refuse_mutated_prefix_before_new_generation(self):
        for mode in ("events", "writes", "steps", "public"):
            x = fixture()
            p = script(x, DELEGATE, WRITE, REPORT, FINAL)
            if mode == "events":
                p.events[1]["output"] += "!"
            if mode == "writes":
                p.current.writes.clear()
            if mode == "steps":
                p.steps[-1] = replace(p.steps[-1], raw=FINAL2)
            if mode == "public":
                p.public["goal"] += "!"
            with self.assertRaises(ValueError):
                script(x, FINAL, prefix=p, at=3)
            self.assertEqual(len(x.calls), 4)

    def test_session_role_and_parameter_table_drift(self):
        x = fixture()
        p = script(x, FINAL)
        for attr, value in (("_roles", {"other"}), ("_tools", {"write": {"extra"}})):
            x.change = lambda s: setattr(s, attr, value)
            with self.assertRaises(ValueError):
                replay(x, p)

    def test_first_handoff_checks_seeded_db_before_private_worker(self):
        x = fixture()

        def corrupt(s):
            if len(x.fake.sessions) == 2:
                s._bank.conn.execute("insert into ledger values(100)")
                s._bank.conn.commit()

        x.change = corrupt
        with self.assertRaisesRegex(ValueError, "handoff reset"):
            script(x, WRITE, DELEGATE, REPORT, FINAL)
        self.assertEqual(len(x.calls), 2)

    def test_worker_tool_limit(self):
        x = fixture()
        p = script(x, *(([DELEGATE] + [WRITE] * 10) * 6 + [DELEGATE] + [WRITE] * 4))
        self.assertTrue(p.m["limit"])
        self.assertEqual(p.m["calls"], 64)
        self.assertTrue(fork05.same(p, replay(x, p)))

    def test_real_meter_dual_stop_and_window(self):
        x = fixture()
        engine = test_acquire44.TestBackend.frozen()
        meters = {s: guided.Meter(engine) for s in ("4", "9")}
        r = x.v.rollout
        seed = next(
            i for i in range(100) if r.nonce(i, "router", 0) % 4 == 0 and r.nonce(i, "router", 1) % 4 == 1
        )
        answers = iter([WRITE, FINAL])
        engine.tokenizer.decode = lambda *a, **k: next(answers)
        p = fork05.run(x.v, meters, x.row, "9", seed)
        self.assertEqual([s.removed for s in p.steps], [0, 1])
        self.assertEqual([c["last"] for c in p.calls], ["tokenizer", "other_stop"])
        q = fork05.run(x.v, meters, x.row, "9", 123, prefix=p, at=1, action=p.steps[1])
        self.assertTrue(fork05.same(p, q))
        self.assertEqual(meters["9"].counts["requests"], 2)
        engine.tokenizer.apply_chat_template = lambda *a, **kw: [2] * 3
        with self.assertRaises(ValueError):
            fork05.run(x.v, meters, x.row, "9", seed, prefix=p, at=1, action=p.steps[1])


if __name__ == "__main__":
    unittest.main()
