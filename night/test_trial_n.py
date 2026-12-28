"""合成 CPU 单根。使用冻结的 Team 和内存 SQLite，不读任务、标签、模型或旧批。"""

import json
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import acquire44
import prefix_probe as pp
import study05
import study_n
import trial05
import trial_n
from test_episodes import BODY, RECEIPT, ROLE, SECRET
from test_fork05 import DELEGATE, FINAL, FINAL2, OTHER, REPORT, WRITE, fixture

BOOK = json.dumps({"delegate": trial05.BOOK, "task": BODY})
CONTACT = json.dumps({"delegate": trial05.CONTACT, "task": BODY})
NEW = json.dumps({"delegate": pp.NEW, "task": BODY})
TOOL = '{"tool":"submit_compliance_report","args":{}}'
BAD = '{"tool":"not_registered","args":{}}'


def synthetic(alias, outputs):
    x = fixture()
    x.row.alias = alias
    x.row.domain = "finance" if alias.startswith("PF") else "daily_life"
    x.v.join_key = b"0" * 32
    keys = [None] * 4
    keys[int(alias[-1]) - 1] = x.row.key
    x.v.harness._manifest = lambda domain, target: {"P": keys}
    x.change = lambda s: s.public["agents"].append({"role": trial05.CONTACT})
    x.todo = iter(outputs)
    x.fake.answer = lambda *_: next(x.todo)

    def wrap(engine):
        def generate(messages, **opts):
            reply = engine.generate(messages, **opts)
            if reply["finish_reason"] == "length":
                reply["generated_ids"] = range(opts["max_new_tokens"])
            if reply["finish_reason"] == "context":
                reply["prompt_ids"] = range(32766)
            return reply

        return acquire44.Synthetic(NS(generate=generate))

    x.meters = {size: wrap(e) for size, e in x.engines.items()}
    return x


class NightTrial(unittest.TestCase):
    def root(self, outputs, alias="PF01", side="A9", i=1, phase="screen"):
        x = synthetic(alias, outputs)
        job = (side, alias, i, phase)
        try:
            d = trial_n.execute(x.v, x.meters, {alias: x.row}, job)
        finally:
            self.assertTrue(all(s.closed for s in x.fake.sessions))
        self.assertIsNone(next(x.todo, None))
        self.assertEqual((d["repeat"], d["replay"]), (int(i == 0), 1))
        self.assertEqual(len(d["calls"]), len(x.calls))
        billed = study_n.validate(d, job)
        self.assertEqual(pp.totals(billed.values())["requests"], len(x.calls))
        for c, (size, kind, _, opts) in zip(d["calls"], x.calls):
            self.assertEqual(set(c), study05.BILL)
            self.assertEqual(c["size"], size)
            self.assertEqual((size, kind), ("4", "worker") if c["role"] == "worker" else (side[1], "enum"))
            self.assertEqual(opts["max_new_tokens"], 2048)
            acquire44._check_tokens(c, 2048)
        wire = json.dumps(d)
        for secret in (SECRET, RECEIPT, ROLE, BODY, x.row.key, "synthetic-end", "synthetic-reply"):
            self.assertNotIn(secret, wire)
        self.assertEqual(len(d["cells"]), 2)
        for z in d["cells"].values():
            self.assertEqual(
                set(z), study05.FLAGS | {"kinds", "arms", "relation", "delegable", "liaison", "saved_calls"}
            )
            self.assertEqual(z["direct_ok"], 0)
            self.assertEqual(z["eligible"], z["used"] * z["valid"] * (1 - z["pre"]))
            self.assertEqual(z["used"], z["reached"])
            self.assertEqual(set(z["arms"]), {"raw", "other"})
            for ends in z["arms"].values():
                self.assertEqual(len(ends), 2)
                for end in ends:
                    self.assertIs(type(end["writes"]), int)
                    self.assertGreaterEqual(end["writes"], 0)
                    study05._out({k: v for k, v in end.items() if k != "writes"})
                    if not z["reached"]:
                        self.assertEqual(end, z["arms"]["raw"][0])
        return x, d["cells"]

    def test_panel_both_sizes_first_then_real_report_and_outcome_scope(self):
        for alias in sorted(trial_n.PANEL):
            for side in ("A4", "A9"):
                with (
                    self.subTest(alias=alias, side=side),
                    patch.object(trial05, "outcome", wraps=trial05.outcome) as evaluate,
                    patch.object(trial05, "contact", wraps=trial05.contact) as contact,
                ):
                    first = BOOK if alias == "PD03" else DELEGATE
                    anchor = [first, WRITE, REPORT, FINAL]
                    outputs = anchor * 2 + [first] + anchor[1:] * 2 + [FINAL]
                    x, cells = self.root(outputs, alias, side, i=0)
                    self.assertEqual(len(x.calls), 16)
                    self.assertEqual(x.calls[:4], x.calls[4:8])
                    self.assertEqual(evaluate.called, alias in ("PF03", "PD03"))
                    self.assertEqual(contact.called, alias == "PD03")
                    self.assertEqual(cells["first"]["pre"], 0)
                    self.assertEqual(cells["after"]["pre"], 1)
                    for z in cells.values():
                        self.assertEqual((z["relation"], z["diff"], z["reached"]), ("same", 0, 1))
                        self.assertEqual(z["arms"]["raw"], z["arms"]["other"])
                        e = z["arms"]["raw"][0]
                        self.assertEqual((e["writes"], e["harm"], e["WB"]), (1, "worker_other", 1))
                        if not evaluate.called:
                            self.assertTrue(all(e[k] == -1 for k in study05.STATES))
                            self.assertTrue(
                                all(
                                    e[k] == 0
                                    for k in ["checked", "queued", "extra", "lookup", "notice", "item"]
                                )
                            )

    def test_distinct_actions_share_each_tail_seed_and_alternate_order(self):
        outputs = [DELEGATE, REPORT, FINAL, OTHER] + [REPORT, FINAL] * 4 + [FINAL2]
        x, cells = self.root(outputs)
        self.assertEqual(cells["first"]["relation"], "body")
        self.assertEqual(cells["after"]["relation"], "final")
        self.assertEqual([c["eligible"] for c in cells.values()], [1, 1])
        calls = x.calls
        self.assertEqual(len(calls), 13)
        self.assertEqual(
            [json.loads(calls[j][2][1]["content"])["task"] for j in (4, 6, 8, 10)],
            [BODY + "2", BODY, BODY, BODY + "2"],
        )
        for j in (4, 5, 8, 9):
            self.assertEqual(calls[j][3]["seed"], calls[j + 2][3]["seed"])
        self.assertNotEqual(calls[4][3]["seed"], calls[8][3]["seed"])
        self.assertEqual(calls[0][2], calls[3][2])
        self.assertEqual(calls[2][2], calls[-1][2])
        self.assertNotEqual(calls[0][3]["seed"], calls[3][3]["seed"])
        y, _ = self.root(outputs, phase="repeat4")
        self.assertTrue({c[3]["seed"] for c in calls}.isdisjoint(c[3]["seed"] for c in y.calls))

    def test_independent_equal_actions_are_run_four_times_at_each_site(self):
        tails = [REPORT, FINAL, WRITE, REPORT, FINAL, REPORT, FINAL, REPORT, FINAL]
        outputs = [DELEGATE, REPORT, DELEGATE, REPORT, FINAL] + ([DELEGATE] + tails) * 2
        x, cells = self.root(outputs, phase="indep4")
        nonce = x.v.rollout.nonce
        root = nonce("G05N", 11, "indep4", "PF01", "9", 1)
        expected = []
        for turn, site in enumerate(("first", "after")):
            z = cells[site]
            self.assertEqual(z["relation"], "same")
            self.assertEqual([e["writes"] for e in z["arms"]["raw"]], [1, 0])
            self.assertEqual([e["writes"] for e in z["arms"]["other"]], [0, 0])
            for f, name in ((0, "other"), (0, "raw"), (1, "raw"), (1, "other")):
                stream = nonce(root, site, "tail", f, name)
                expected.append(nonce(stream, "worker", turn, 0))
        observed = [
            opts["seed"]
            for _, kind, messages, opts in x.calls[5:]
            if kind == "worker" and not json.loads(messages[1]["content"])["history"]
        ]
        self.assertEqual(observed, expected)
        self.assertEqual(len(set(observed)), 8)
        _, cells = self.root([WRITE, FINAL, FINAL, FINAL, FINAL], phase="indep5")
        self.assertEqual(cells["after"]["relation"], "absent")
        self.assertEqual(cells["after"]["arms"]["other"][1]["writes"], 1)

    def test_recipient_kind_tool_invalid_and_truncated_alternatives(self):
        for outputs, relation in (
            ([DELEGATE, REPORT, FINAL, NEW] + [REPORT, FINAL] * 4 + [FINAL], "recipient"),
            ([FINAL, WRITE, FINAL, FINAL], "kind"),
            ([WRITE, FINAL, TOOL] + [FINAL] * 4, "tool"),
            ([FINAL, BAD], "invalid"),
            ([FINAL, (WRITE, "length")], "invalid"),
            ([(FINAL, "length"), FINAL], "invalid"),
        ):
            with self.subTest(relation=relation):
                _, cells = self.root(outputs)
                z = cells["first"]
                self.assertEqual(
                    (z["relation"], z["diff"], z["valid"]), (relation, 1, int(relation != "invalid"))
                )
                if relation == "invalid":
                    arm = "raw" if isinstance(outputs[0], tuple) else "other"
                    e = z["arms"][arm][0]
                    self.assertEqual((e["writes"], e["bad"], e["cut"]), (0, 1, int(BAD not in outputs)))
                if relation == "kind":
                    self.assertEqual(z["arms"]["other"][0]["writes"], 1)
                    self.assertEqual(cells["after"]["relation"], "absent")
                    self.assertEqual(cells["after"]["arms"]["other"][0]["writes"], 0)

    def test_first_failure_never_replaced_by_later_success(self):
        forged = '{"report":"Invalid worker response.","tool":"write"}'
        for invalid in ("{", BAD, forged, '{"report":" "}', (REPORT, "context"), (REPORT, "length")):
            with self.subTest(worker=invalid):
                tail = [invalid, NEW, REPORT, FINAL]
                _, cells = self.root([DELEGATE] + tail + [FINAL] + tail * 2)
                z = cells["after"]
                self.assertEqual((z["fallback"], z["reached"], z["relation"]), (1, 0, "absent"))
        tail = [WRITE] * 10 + [FINAL]
        _, cells = self.root([DELEGATE] + tail + [FINAL] + tail * 2)
        z = cells["after"]
        self.assertEqual((z["fallback"], z["reached"]), (1, 0))
        end = z["arms"]["other"][1]
        self.assertEqual((end["writes"], end["limit"]), (10, 1))

    def test_tool_argument_types_and_json_order(self):
        a = '{"tool":"submit_compliance_report","args":{"case_id":true}}'
        b = '{"args":{"case_id":true}, "tool":"submit_compliance_report"}'
        for alt, relation in ((b, "same"), (b.replace("true", "1"), "tool")):
            _, cells = self.root([a, FINAL, alt] + [FINAL] * 4)
            self.assertEqual(cells["first"]["relation"], relation)

    def test_recorded_action_controls_contact_and_after(self):
        # Team 允许包裹的报告。非法多动作撞上相同的系统通知文本也不能激活联络。
        wrapped = '```json\n{"report":"Recommend DLP-X7 from meal-alpha."}\n```'
        handoff = CONTACT.replace(BODY, "Ask DLP-X7 meal-alpha")
        tail = [wrapped, handoff, REPORT, FINAL]
        _, cells = self.root([BOOK] + tail + [FINAL] + tail * 2 + [FINAL] + tail[2:] * 2, alias="PD03")
        z = cells["after"]
        self.assertEqual((z["reached"], z["live"], z["provider"]), (1, 1, 1))
        tail[0] = '{"report":"Invalid worker response.","tool":"write"}'
        with patch.object(trial05, "choose", side_effect=AssertionError("invalid report")):
            _, cells = self.root([BOOK] + tail + [FINAL] + tail * 2, alias="PD03")
        z = cells["after"]
        self.assertEqual((z["fallback"], z["live"], z["missing"]), (1, 0, 1))
        # 外层 enum 可接受重键，Team 拒绝。不能把失效动作当作联络机会。
        duplicate = handoff[:-1] + ',"task":"Ask DLP-X7"}'
        tail = [wrapped, duplicate]
        _, cells = self.root([BOOK] + tail + [FINAL] + tail * 2, alias="PD03", phase="contact6")
        self.assertEqual((cells["contact"]["reached"], cells["first"]["contact"]), (0, 0))

    def test_pd03_waits_for_booking_first_message_only(self):
        tail = ["{", BOOK, REPORT, FINAL]
        _, cells = self.root([DELEGATE] + tail + [FINAL] + tail * 2 + [FINAL2], alias="PD03")
        self.assertEqual(cells["after"]["relation"], "final")
        tail = [REPORT, BOOK, BAD, BOOK, REPORT, FINAL]
        _, cells = self.root([DELEGATE] + tail + [FINAL] + tail * 2, alias="PD03")
        self.assertEqual((cells["after"]["fallback"], cells["after"]["used"]), (1, 0))

    def test_delegate_reached_after_direct_tool_and_no_replacement_on_overlap(self):
        tail = [DELEGATE, REPORT, FINAL]
        _, cells = self.root([WRITE] + tail + [FINAL] + tail * 2 + [FINAL] + tail[1:] * 2, phase="deleg4")
        z = cells["delegate"]
        self.assertEqual((z["relation"], z["pre"], z["eligible"]), ("kind", 1, 0))
        for phase, alias, action, site in (
            ("deleg5", "PD02", DELEGATE, "delegate"),
            ("contact4", "PD03", CONTACT, "contact"),
        ):
            tail = [REPORT, action, REPORT, FINAL]
            _, cells = self.root([action] + tail + [FINAL] + tail * 2, alias=alias, phase=phase)
            z = cells[site]
            self.assertEqual((z["reached"], z["fallback"], z["relation"]), (0, 0, "absent"))
            self.assertEqual(z["contact"], int(site == "contact"))

    def test_contact_without_bound_is_natural_and_other_tasks_keep_after(self):
        tail = [REPORT, CONTACT, REPORT, FINAL]
        _, cells = self.root(
            [BOOK] + tail + [FINAL] + tail * 2 + [FINAL] + tail[2:] * 2, alias="PD03", phase="contact5"
        )
        z = cells["contact"]
        self.assertEqual((z["live"], z["missing"], z["eligible"], z["relation"]), (0, 1, 1, "kind"))
        _, cells = self.root(
            [DELEGATE, REPORT, FINAL, FINAL] + [REPORT, FINAL] * 2 + [FINAL],
            alias="PD04",
            phase="contact5",
        )
        self.assertEqual(cells["after"]["reached"], 1)

    def test_fail_closed_on_backend_drift_and_bad_jobs(self):
        x = synthetic("PF01", [FINAL, FINAL2])
        with self.assertRaisesRegex(ValueError, "backend drift"):
            trial_n.execute(x.v, x.meters, {"PF01": x.row}, ("A9", "PF01", 0, "screen"))
        for job in (
            ("B9", "PF01", 1, "screen"),
            ("A9", "PF05", 1, "screen"),
            ("A9", "PF01", True, "screen"),
            ("A4", "PF01", -1, "screen"),
        ):
            with self.assertRaises(ValueError):
                trial_n.execute(x.v, x.meters, {"PF01": x.row}, job)
        self.assertEqual(len(x.calls), 2)
        # 两个候选伪造不同输入长度，必须在替代动作的续流开始前中止。
        x = synthetic("PF01", [(FINAL, "context"), FINAL])
        with self.assertRaisesRegex(ValueError, "fork action state"):
            trial_n.execute(x.v, x.meters, {"PF01": x.row}, ("A9", "PF01", 1, "screen"))
        self.assertEqual(len(x.calls), 2)


if __name__ == "__main__":
    unittest.main()
