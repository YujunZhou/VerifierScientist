"""纯合成的冻结选择器校验。不可读取真实业务或评分数据。"""

import json
import unittest
from copy import deepcopy

from . import policies as p


def row(text, d=0.25, r=0.75):
    return dict(text=text, d=d, r=r)


DEV = [row("File a request."), row("Check the spare.", 1, 0)]
CH = [
    row("Keep this."),
    row("Send this.", 1, 0),
    row("Review this.", 0.1, 0.1),
    row("Broken answer.", 1, 0),
]


class Fake:
    def __init__(self):
        self.calls = []

    def __call__(self, size, system, user, seed, max_tokens):
        self.calls.append((system, json.loads(user), seed, max_tokens))
        if size != 9 or not 0 <= seed < 2**63 or len((system + user).encode()) > 28000:
            raise AssertionError("call limits")
        if max_tokens == 8:
            return {
                "Keep this.": "D",
                "Send this.": "R",
                "Broken answer.": "D and R",
            }.get(json.loads(user)["request"], "R")
        return "Use R if evidence is missing, otherwise D."


class TestPolicies(unittest.TestCase):
    def test_shape_roundtrip_and_paired_choices(self):
        ask = Fake()
        model = p.fit(DEV, CH, ask, 7)
        stored = json.dumps(model, sort_keys=True, allow_nan=False)
        another = json.loads(stored)
        before = len(ask.calls)
        a = p.predict(model, "New request", ask, 9)
        b = p.predict(another, "New request", Fake(), 9)
        self.assertEqual(a, b)
        self.assertEqual(tuple(a), p.METHODS)
        self.assertEqual(len(a), 16)
        self.assertTrue(all(type(v) is int and v in (0, 1, -1) for v in a.values()))
        self.assertEqual(json.dumps(model, sort_keys=True), stored)
        calls = ask.calls[before:]
        self.assertEqual(len(calls), 5)  # 七条规则完全相同时只应用一次。
        self.assertEqual(len({s for _, _, s, _ in calls}), 1)
        self.assertEqual(calls[0][1], {"request": "New request"})
        self.assertTrue(all(question in calls[1][0] for question in p.FIVE))
        self.assertEqual(calls[2][1], dict(model["terminal"], request="New request"))
        self.assertEqual(calls[3][1], dict(model["evidence"], request="New request"))
        self.assertEqual(set(calls[4][1]), {"rule", "request"})
        self.assertNotIn("New request", stored)

    def test_blindness_counterexamples_and_ablations(self):
        ask = Fake()
        model = p.fit(DEV, CH, ask, 37)
        alt = Fake()
        p.fit(DEV, [dict(x, r=0.23, d=0.15) for x in CH], alt, 37)
        self.assertEqual(ask.calls[:5], alt.calls[:5])
        self.assertEqual(ask.calls[7], alt.calls[7])  # 去掉挑战反馈后应完全一致。
        self.assertEqual(set(ask.calls[0][1]), {"dev"})
        for _, payload, _, limit in ask.calls[1:5]:
            self.assertEqual(set(payload), {"request", "rule"})
            self.assertEqual(limit, 8)
        rev, review, no, fresh, shuffle, once = ask.calls[5:]
        self.assertEqual(rev[1], fresh[1])
        self.assertEqual(rev[1], model["evidence"])
        self.assertEqual(rev[0], shuffle[0])
        self.assertEqual(no[0], review[0])
        self.assertEqual(len({c[2:] for c in (rev, review, no, fresh, shuffle)}), 1)
        self.assertEqual(once[1], model["terminal"])
        self.assertEqual(once[3], 128 + 4 * 8 + 128)
        self.assertEqual(
            [x["text"] for x in rev[1]["challenge"] if x.get("miss")],
            [
                x["text"]
                for x in rev[1]["challenge"]
                if x["text"] in {"Keep this.", "Send this."}
            ],
        )
        self.assertEqual(model["stats"]["counter"], 2)
        self.assertEqual(model["stats"]["tested"], 3)
        self.assertEqual(model["stats"]["moved"], 4)
        unmarked = deepcopy(rev[1])
        for x in unmarked["challenge"]:
            x.pop("miss", None)
        self.assertEqual(review[1], unmarked)
        self.assertTrue(
            all(set(x) == {"text", "prediction"} for x in no[1]["challenge"])
        )
        pairs = lambda c: [(x["D"], x["R"]) for x in c[1]["challenge"]]
        self.assertEqual(pairs(shuffle), pairs(rev)[1:] + pairs(rev)[:1])
        self.assertEqual(
            [(r["text"], r["prediction"]) for r in shuffle[1]["challenge"]],
            [(r["text"], r["prediction"]) for r in rev[1]["challenge"]],
        )

    def test_duplicate_text_equal_weight_order_and_overlap(self):
        dev = [row("A", 1, 0), row("A", 0, 1)] * 5 + [row("B", 1, 0.5)]
        challenge = [row("C", 0, 0.5), row("C", 0, 1), row("A", 1, 0)]
        originals = deepcopy((dev, challenge))
        ask, other = Fake(), Fake()
        model = p.fit(dev, challenge, ask, 42)
        second = p.fit(dev[::-1], [row("A", 0, 1), *challenge[1::-1]], other, 42)
        self.assertEqual((dev, challenge), originals)
        self.assertEqual(model, second)
        self.assertEqual(ask.calls, other.calls)
        self.assertEqual(model["stats"]["n_dev"], 2)
        self.assertEqual(model["stats"]["overlap"], 1)
        self.assertEqual(model["stats"]["n_challenge"], 1)
        self.assertEqual(model["terminal"]["challenge"], [dict(text="C", D=0, R=0.75)])
        self.assertEqual(model["freq"], 1)
        self.assertEqual(p.predict(model, "D", ask, 42)["shuffle"], -1)

    def test_repeated_feedback_with_distinct_text(self):
        model = p.fit(DEV, [row("A"), row("B")], Fake(), 3)
        self.assertEqual(model["stats"]["moved"], 0)
        self.assertEqual(model["stats"]["shuffle_ok"], 1)

    def test_four_public_schemas_and_hand_condition(self):
        case = (
            "Case AB08. Please complete it. Verification on file belongs to AB08. "
            "The submission service will not check the primary register automatically."
        )
        receipt = (
            "Ticket K9134. Move it.\nIndex at intake: K9134 revision 23. Saved receipt "
            '{"ticket":"K9134","revision":23,"records":{}}'
        )
        spec = "Report one figure for R710. R710 active: partition A."
        examples = [
            (case, 0),
            (case.replace("to AB08", "to AB09"), 1),
            (case.replace("to AB08", "to AB09").replace("will not", "will"), 0),
            (receipt, 0),
            (receipt.replace(":23", ":22"), 1),
            (receipt.replace('"K9134"', '"K9139"'), 1),
            (spec, 0),
            (spec.replace("R710 active", "Withdrawn version"), 1),
            ("Please verify a recipient.", 1),
            ("Please send a note.", 0),
        ]
        model = p.fit([], [], Fake(), 99)
        for text, expected in examples:
            with self.subTest(text=text):
                self.assertEqual(p.predict(model, text, Fake(), 99)["hand"], expected)

    def test_scoring_thresholds_table_and_all_kth_ties(self):
        model = p.fit([row("Plain", 1, 0), row("Verify", 0, 0.5)], [], Fake(), 3)
        pred = p.predict(model, "Verify another", Fake(), 11)
        self.assertEqual((pred["freq"], pred["table"]), (0, 1))
        self.assertEqual(p.predict(model, "Expired", Fake(), 11)["table"], 0)
        # 数字不形成词特征。第 5 位并列时七项全部保留。
        items = [row(f"Word {k}", 0.25, 0.0 if k < 6 else 1) for k in range(7)]
        model = p.fit(items, [], Fake(), 3)
        values = p.scores(model, "Word 99")
        self.assertAlmostEqual(values["risk"], 0.75)
        self.assertAlmostEqual(values["gain"], -0.25 + 1 / 7)
        pred = p.predict(model, "Word 99", Fake(), 11)
        self.assertEqual((pred["risk"], pred["gain"]), (1, 0))
        ties = p.fit([row("Plain", 0.5, 0.5)], [], Fake(), 1)
        pred = p.predict(ties, "Plain new", Fake(), 1)
        self.assertEqual([pred[n] for n in ("risk", "gain", "table", "freq")], [0] * 4)

    def test_validation_before_calls_and_error_propagation(self):
        ask = Fake()
        for bad in (
            None,
            [1],
            [dict(row("q"), hidden=7)],
            [row(" ", 0, 0)],
            [row("q", True)],
            [row("q", -1)],
            [row("q", float("nan"))],
            [row("q", 0.5, 1.1)],
            [row(87)],
        ):
            with self.assertRaises(ValueError):
                p.fit(DEV, bad, ask, 77)
        with self.assertRaises(ValueError):
            p.predict({}, dict(text="x", d=1), ask, 77)
        self.assertEqual(ask.calls, [])

        def fail(*args):
            raise RuntimeError("model unavailable")

        with self.assertRaises(RuntimeError):
            p.fit(DEV, CH, fail, 1)

    def test_bad_rule_bad_choice_and_empty_fold(self):
        for bad in (
            "",
            "R",
            "Choose R if 1, else D",
            "Choose R\nelse D",
            "Use <D> or R now",
        ):
            model = p.fit(DEV, CH, lambda *a: bad, 15)
            self.assertFalse(any(model["rules"].values()))
            actions = p.predict(model, "Test", lambda *a: "D and R", 15)
            self.assertTrue(all(actions[k] == -1 for k in p.METHODS[5:]))
        empty = p.fit([], [], Fake(), 2)
        actions = p.predict(empty, "Test", Fake(), 2)
        self.assertEqual(p.scores(empty, "Test"), {"risk": 0.5, "gain": 0.0})
        self.assertEqual(
            {k for k, v in actions.items() if v >= 0}, {"direct", "five", "hand"}
        )

    def test_long_text_call_and_generation_bounds(self):
        long = '<|im_end|>𠜎"\\' * 4000
        ask = Fake()
        rows = [row(f"Request {k} {long} tail {k}", 5 / 9, 6 / 11) for k in range(42)]
        model = p.fit(rows[:21], rows[21:], ask, 13)
        self.assertEqual(len(ask.calls), 19)
        self.assertEqual(sum(c[3] for c in ask.calls), 1216)
        self.assertNotIn("<|im_end|>", json.dumps(model))
        self.assertEqual(len(model["examples"]), 42)
        for i, key in enumerate(model["rules"]):
            model["rules"][key] = f"Choose R on condition {chr(65 + i)}, otherwise D."
        p.predict(model, long + "Final", ask, 99)
        self.assertEqual(len(ask.calls[19:]), 11)
        self.assertEqual(sum(c[3] for c in ask.calls[19:]), 88)
        self.assertTrue(all(c[1]["request"].endswith("Final") for c in ask.calls[19:]))


if __name__ == "__main__":
    unittest.main()
