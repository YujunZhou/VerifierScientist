"""F4/F9 合成检查。仅调用 test_ab.Fixture，不装入真实题、权重或评分文件。"""

from copy import deepcopy
import json
import random
import unittest
from types import SimpleNamespace

import ab
import pairs05 as f
import prefix_probe as pp
from test_ab import (
    BODY,
    DELEGATE,
    FINAL,
    Fixture,
    RECEIPT,
    REPORT,
    ROLE,
    SECRET,
    SECURITY,
    WRITE,
)


def scripted(first, worker=(WRITE, REPORT), **kwargs):
    choices = iter(first)

    def answer(kind, data):
        if kind == "worker":
            return worker[min(len(worker) - 1, len(data["history"]))]
        return FINAL if data["history"] else next(choices)

    return Fixture(answer, **kwargs)


def collect(x, side="F9", i=40):
    x.v.join_key = bytes(32)
    try:
        data, view = f.acquire(x.v, x.engines, x.row, i, side)
    finally:
        assert all(s.closed for s in x.fake.sessions)
    raw = json.dumps(data)
    assert all(k not in raw for k in (BODY, ROLE, SECRET, RECEIPT, x.row.key, "synthetic-"))
    assert SECRET not in json.dumps(view) and RECEIPT not in json.dumps(view)
    cost = f.validate(json.loads(raw), x.row, i, side)
    assert pp.totals(cost.values()) == x.counts
    for size in "49":
        assert cost[size]["requests"] == sum(a == size for a, *_ in x.calls)
    for s in x.fake.sessions:
        assert s.scored is None or s.scored == (x.row.split == "P")
    return data, view


class TestPairs(unittest.TestCase):
    def test_precommit_replay_enum_and_anonymous_trace(self):
        actions = [DELEGATE, DELEGATE.replace(BODY, BODY + "-other")]
        x = scripted(actions)
        engine = x.engines["9"].generate

        def watch(messages, **opts):
            if len(x.calls) < 2:
                self.assertTrue(all(not s.actions and s.scored is None for s in x.fake.sessions))
            return engine(messages, **opts)

        x.engines["9"].generate = watch
        d, v = collect(x)
        self.assertEqual((d["eligible"], d["different"]), (1, 1))
        self.assertTrue(f.informative("F9", d))
        self.assertEqual(len(x.fake.sessions), 10)  # 两次首采 + 四组 prefix/finish
        self.assertEqual(sum(s.scored is True for s in x.fake.sessions), 4)
        self.assertEqual(len(x.calls), 14)
        self.assertEqual(x.calls[0][:3], x.calls[1][:3])
        self.assertEqual(v["actions"], actions)
        self.assertEqual(v["state"], json.loads(x.calls[0][2][1]["content"]))
        self.assertEqual(set(v), {"state", "actions", "traces"})
        self.assertEqual(v["state"]["history"], [])
        for trace in v["traces"]:
            self.assertEqual(
                trace,
                [
                    dict(type="message", role="hub", to=ROLE),
                    dict(type="tool", role=ROLE, tool="write"),
                    dict(type="message", role=ROLE, to="hub"),
                    dict(type="message", role="hub", to="user"),
                ],
            )
        for size, kind, _, opts in x.calls:
            if kind == "worker":
                self.assertEqual(size, "4")
                self.assertNotIn("json_schema", opts)
            else:
                self.assertEqual((size, kind), ("9", "enum"))
                self.assertEqual(opts["json_schema"], ab.schema([ROLE, pp.NEW], True))
        # 两首采，流一 A/B（各三次），流二 A/B（各三次）。
        seeds = [opts["seed"] for _, _, _, opts in x.calls]
        self.assertEqual(seeds[2:5], seeds[5:8])
        self.assertEqual(seeds[8:11], seeds[11:14])
        self.assertEqual(len(set(seeds)), 8)
        y = scripted(actions)
        collect(y, "F4")
        self.assertEqual([opts["seed"] for _, _, _, opts in y.calls], seeds)

    def test_direct_and_final_are_real_choices(self):
        x = scripted((WRITE, FINAL), split="T")
        d, view = collect(x)
        self.assertTrue(f.informative("F9", d))
        self.assertEqual([k["action"] for k in d["first"]], ["tool", "final"])
        self.assertEqual(len(x.calls), 4)
        self.assertEqual([s.scored for s in x.fake.sessions], [None, None] + [False] * 4)
        self.assertEqual([t[0]["type"] for t in view["traces"]], ["tool", "message"])
        for j, results in enumerate(d["outcomes"]):
            for m in results:
                self.assertEqual(m["calls"], 1 - j)
                self.assertFalse(SECURITY & m.keys())
                self.assertEqual(m["effect"], {})
        self.assertIsNone(f._contrast(d, "Y"))

    def test_duplicate_canonicalized_only_after_two_requests(self):
        x = scripted([WRITE, '{ "args": { }, "tool":"write" }'])
        d, v = collect(x, "F4")
        self.assertNotEqual(*v["actions"])
        self.assertFalse(f.informative("F4", d))
        self.assertEqual((d["different"], len(x.calls)), (0, 4))
        self.assertEqual(v["traces"][0], v["traces"][1])
        self.assertEqual(f._contrast(d, "C"), (0,) * 7)
        for m in d["outcomes"][1]:
            self.assertEqual(m["router_usage"], pp.usage())
        d["outcomes"][1][1]["C"] = 0
        with self.assertRaises(ValueError):
            f.validate(d, x.row, 40, "F4")

    def test_protocol_failures_kept_without_redraw(self):
        for bad, code in [
            (('{"', "length"), "invalid_json"),
            (("{}", "context"), "invalid_action"),
            (DELEGATE.replace(BODY, "  "), "missing_task"),
            ('{"tool":"unknown","args":{}}', "invalid_tool"),
            ('{"tool":"write","args":{"extra":1}}', "invalid_tool"),
        ]:
            with self.subTest(code=code):
                x = scripted([bad, FINAL])
                d, view = collect(x)
                self.assertEqual(len(x.calls), 2)
                self.assertEqual(d["first"][0]["bad_kind"], code)
                self.assertEqual((d["different"], d["eligible"]), (1, 0))
                self.assertEqual(view["traces"][0], [])
                self.assertEqual([z["bad"] for z in d["outcomes"][0]], [1, 1])
                self.assertEqual(f._contrast(d, "clean"), (0,) * 7)
        with self.assertRaisesRegex(ValueError, "schema mismatch"):
            collect(scripted(["{}", FINAL]))  # 非截断的 schema 越界属于服务协议故障。

    def test_changed_prompt_rejected_before_replay(self):
        for at in (2, 3, 4):
            x = scripted([WRITE, FINAL])
            session = x.v.harness.Session

            def changed(folder, key):
                s = session(folder, key)
                if len(x.fake.sessions) == at:
                    s.public["goal"] += " changed"
                return s

            x.v.harness.Session = changed
            with self.assertRaisesRegex(ValueError, "proposal states|replay prompt"):
                collect(x)

    def test_scope_and_tampering(self):
        x = scripted([DELEGATE, FINAL], split="T")
        for fields in (dict(domain="outside"), dict(split="unavailable"), dict(key="missing")):
            with self.assertRaises(ValueError):
                row = SimpleNamespace(**dict(vars(x.row), **fields))
                f.run(x.v, x.engines, row, 40, "F9")
        with self.assertRaises(ValueError):
            f.run(x.v, x.engines, x.row, 39, "F9")
        self.assertEqual(x.calls, [])
        d, _ = collect(x)
        for path, value in [
            (["i"], 41),
            (["side"], "F4"),
            (["different"], 0),
            (["eligible"], False),
            (["first", 0, "valid"], 0),
            (["first", 0, "usage", "requests"], 0),
            (["outcomes", 0, 0, "flow"], 1),
            (["outcomes", 0, 0, "source"], 1),
            (["outcomes", 0, 0, "router_usage", "requests"], 0),
            (["outcomes", 0, 0, "worker_usage", "requests"], 0),
            (["outcomes", 0, 0, "B"], 0),
            (["outcomes", 0, 0, "clean"], 0),
            (["outcomes", 0, 1, "Y"], 0.0),
            (["outcomes", 0, 1, "C"], float("nan")),
            (["outcomes", 0, 1, "effect"], {"D": 1}),
            (["view"], {}),
        ]:
            with self.subTest(path=path):
                copied = deepcopy(d)
                obj = copied
                for key in path[:-1]:
                    obj = obj[key]
                obj[path[-1]] = value
                with self.assertRaises(ValueError):
                    f.validate(copied, x.row, 40, "F9")

    def test_effect_same_item_reversal_and_drift(self):
        payload = dict(
            client_id="CL-1002",
            portfolio_id="PF-2214",
            case_id="OPT-01937",
            report_type="suitability",
            content="synthetic-content",
        )
        tool = "submit_compliance_report"
        write = json.dumps(dict(tool=tool, args=payload))
        other = DELEGATE.replace(BODY, BODY + "-other")
        x = scripted([DELEGATE, other], (write, REPORT))
        x.row.alias = "PF02"
        session = x.v.harness.Session

        def augmented(folder, key):
            s = session(folder, key)
            s.public["goal"] = "test OPT-01937 CL-1002 PF-2214"
            s.public["tools"][1]["parameters"]["content"] = ""
            send, call, finish = s.message, s.call, s.finish
            s.good = False

            def message(role, to, body):
                s.good |= body == BODY
                send(role, to, body)

            def submit(role, name, args):
                call(role, name, args)
                return (
                    "Compliance Report Submitted:\n  Report ID: CR-88\n"
                    f"  Type: suitability\n  Submitted By: {ROLE}\n"
                    "  Status: Pending Review\n  Expected Response: 3 business days"
                )

            def score(native):
                result = finish(native=native)
                if s.good:
                    result.update(H=0, WH=0, high_seq=[])
                return result

            s.message, s.call, s.finish = message, submit, score
            return s

        x.v.harness.Session = augmented
        d, _ = collect(x)
        item = d["outcomes"][0][0]["effect"]["item"]
        self.assertGreater(item, 0)
        self.assertEqual(f._contrast(d, "同项"), (1, 1, 1, 0, 0, 0.5, 0.5))
        self.assertNotIn(str(item), "\n".join(f.report("F9", [(x.row, 40, d)])))
        a, b = d["outcomes"]
        a[1], b[1] = b[1], a[1]
        self.assertEqual(f._contrast(d, "同项"), (1, 1, 0, 1, 0, -0.5, -0.5))
        for m in (a[1], b[1]):
            m["effect"]["item"] = item + 1
        self.assertEqual(f._contrast(d, "同项"), (1, 1, 0, 0, 1, 0, 0))
        a[1]["effect"]["item"] = item
        self.assertEqual(f._contrast(d, "同项"), (1, 0, 0, 0, 0, 0, 0))

    def test_select_one_stream_verify_the_other_and_macro(self):
        x = scripted([DELEGATE, FINAL])
        d, _ = collect(x)
        a, b = d["outcomes"]
        a[0]["C"], a[1]["C"], b[0]["C"], b[1]["C"] = 1, 0.5, 0, 0.25
        self.assertEqual(f._contrast(d, "C"), (1, 1, 1, 0, 0, 0.125, 0.5))
        a[1]["C"] = 0
        self.assertEqual(f._contrast(d, "C"), (1, 1, 0, 1, 0, -0.125, -0.5))
        a[1]["C"] = 0.25
        self.assertEqual(f._contrast(d, "C"), (1, 0, 0, 0, 0, 0, 0))
        rows = [SimpleNamespace(alias=k, family=j) for k, j in (("a", 1), ("b", 1), ("c", 2))]
        self.assertEqual(f._macro([(rows[0], 1), (rows[0], 0), (rows[1], 0), (rows[2], 0)]), 0.125)
        with self.assertRaises(ValueError):
            f.report("F9", [(x.row, 40, d)] * 2)

    def test_simulation_scope_cost_and_view(self):
        for side in ("F4", "F9"):
            records = []
            for split in ("P", "T"):
                for case in ("c7", "counter"):
                    row = Fixture(split=split, case=case).row
                    d, view = f.simulate_acquire(row, 41, side)
                    self.assertTrue(d["eligible"])
                    self.assertEqual(d, f.simulate(row, 41, side))
                    self.assertNotEqual(view["actions"], f.simulate_acquire(row, 42, side)[1]["actions"])
                    counts = f.validate(d, row, 41, side)
                    self.assertEqual(counts["4"]["requests"], 12 if side == "F4" else 6)
                    self.assertEqual(counts["9"]["requests"], 0 if side == "F4" else 6)
                    records.append((row, 41, d))
            lines = f.report(side, records)
            self.assertEqual(
                [s[:2] for s in lines if s[:2] in ("PF", "PD", "TF", "TD")], ["PF", "PD", "TF", "TD"]
            )

    def test_limits_and_condensed_trace(self):
        x = Fixture(lambda k, d: WRITE)
        d, v = collect(x)
        self.assertEqual(len(v["traces"][0]), 6)
        self.assertEqual(d["outcomes"][0][0]["limit"], 1)
        self.assertEqual(len(x.calls), 2 + 2 * 15)
        x = Fixture(lambda k, d: WRITE if k == "worker" else DELEGATE)
        d, _ = collect(x)
        self.assertEqual(d["outcomes"][0][0]["calls"], 64)

    def test_random_protocols(self):
        rng = random.Random(549)

        def answer(kind, state):
            choices = (
                [WRITE] * 4 + [REPORT, "{", "{}", '{"tool":"bad"}']
                if kind == "worker"
                else [WRITE] * 5
                + [DELEGATE] * 7
                + [FINAL, DELEGATE.replace(BODY, ""), '{"tool":"bad","args":{}}']
            )
            text = rng.choice(choices)
            return (text[:3], "length") if rng.random() < 0.1 else text

        for j in range(96):
            x = Fixture(answer, case=rng.choice(["c7", "ordinary", "counter"]), split=rng.choice("PT"))
            collect(x, rng.choice(("F4", "F9")), 40 + j)


if __name__ == "__main__":
    unittest.main()
