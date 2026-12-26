"""仅合成测试。使用固定 v3 Team、内存 Session 和脚本引擎，不装入任何真实题。"""

import json
import random
import unittest
from copy import deepcopy
from types import SimpleNamespace

import episodes
import prefix_probe as pp
from test_episodes import (
    BODY,
    DELEGATE,
    FINAL,
    RECEIPT,
    REPO,
    REPORT,
    ROLE,
    SECRET,
    SECURITY,
    WRITE,
    Synthetic,
)

import ab


def demo(arm, data):
    if arm == "worker":
        return REPORT if data["history"] else WRITE
    if arm in ("persist", "coord"):
        return FINAL if data["history"] else DELEGATE
    if arm == "replan":
        return DELEGATE
    if arm == "retry":
        return WRITE
    if arm == "raw":
        return FINAL if data["history"] and data["history"][-1]["type"] == "tool" else WRITE
    return FINAL if data["history"] else DELEGATE


class Fixture:
    def __init__(self, answer=demo, split="P", case="ordinary"):
        r = pp.modules(REPO, files=("vs/rollout.py",)).rollout
        self.fake = fake = Synthetic(r, answer, split=split, case=case)
        self.v = SimpleNamespace(rollout=r, harness=fake.h)
        self.row = fake.row
        self.row.alias = split + self.row.domain[0].upper() + "00"
        self.calls = []
        self.counts = pp.usage()
        self.engines = {k: SimpleNamespace(generate=self._engine(k)) for k in ("4", "9")}

    def _engine(self, size):
        def generate(messages, **opts):
            system, data = messages[0]["content"], json.loads(messages[1]["content"])
            assert SECRET not in json.dumps(messages) and opts["mode"] == "base"
            schema = opts.get("json_schema")
            if system.startswith(self.v.rollout.WORKER):
                assert size == "4" and schema is None and ab.ROSTER not in system
                assert pp.COORDINATE not in system and episodes.REPLAN not in system
                kind = "worker"
            elif system.endswith(episodes.REPLAN):
                kind = "replan"
            elif system.endswith(ab.RETRY):
                kind = "retry"
            elif schema is not None:
                if pp.COORDINATE in system:
                    kind = "coord"
                else:
                    kind = "enum" if "enum" in schema["anyOf"][1]["properties"]["delegate"] else "json"
            elif ab.ROSTER in system:
                kind = "list"
            else:
                kind = "persist" if pp.COORDINATE in system else "raw"
            self.calls.append((size, kind, deepcopy(messages), deepcopy(opts)))
            response = self.fake.answer(kind, data)
            text, reason = response if isinstance(response, tuple) else (response, "eos")
            reply = dict(
                text=text,
                finish_reason=reason,
                prompt_ids=list(range(2 + len(data["history"]))),
                generated_ids=[3, 4],
            )
            pp.count_tokens(self.counts, reply)
            return reply

        return generate

    def run(self, kind="B", size="4", i=24):
        try:
            arms = ab.run(self.v, self.engines, self.row, i, kind, size)
        finally:
            assert all(s.closed for s in self.fake.sessions)
        assert self.counts == ab.validate(arms, self.row, i, kind, size)
        assert all(s.scored == (self.row.split == "P") for s in self.fake.sessions if s.scored is not None)
        assert all(k not in json.dumps(arms) for k in (ROLE, BODY, SECRET, RECEIPT, self.row.key))
        return arms


def simulate(kind="B", size="4", i=24, split="P", case="ordinary"):
    x = Fixture(split=split, case=case)
    return x.run(kind, size, i), x.row, x.counts


def exercise_random(n=360):
    """固定种子的状态机压力检查。合成文本和假 token，不解释为效果或真实成本。"""
    rng = random.Random(218)

    def answer(kind, data):
        if kind == "worker":
            x = rng.choice([WRITE] * 10 + ["{", "{}", '{"tool":"w"}', REPORT])
        else:
            choices = (
                [WRITE] * 5
                + [DELEGATE] * 8
                + [FINAL, '{"tool":"missing","args":{}}', '{"delegate":"compliance_analyst","task":"  "}']
            )
            if kind not in ("enum", "coord"):
                choices.append('{"delegate":"misspelled","task":"..."}')
            if kind not in ("enum", "coord", "json"):
                choices += ["{", "{}"]
            x = rng.choice(choices)
        if rng.random() < 0.10:
            return x[:3], rng.choice(["context", "length"])
        return x

    physical = logical = arms = 0
    for i in range(n):
        kind, size = ("A4", "A9", "B4")[i % 3]
        x = Fixture(answer, split="P" if i % 2 else "T", case=rng.choice(["counter", "ordinary", "c7"]))
        rows = x.run(kind, size, 24)
        copied = json.loads(json.dumps(rows, sort_keys=True))
        cost = ab.validate(copied, x.row, 24, kind, size)
        arms += len(rows)
        physical += cost["requests"]
        logical += sum(a["usage"]["requests"] for a in rows.values())
    return dict(roots=n, arms=arms, logical=logical, physical=physical)


class TestAB(unittest.TestCase):
    def test_schema_exact_delta_and_nested_args(self):
        names = [ROLE, pp.NEW]
        constrained = ab.schema(names, True)
        obj, delegate, final = constrained["anyOf"]
        self.assertEqual(delegate["properties"]["delegate"].pop("enum"), names)
        self.assertEqual(constrained, ab.schema(names))
        self.assertEqual(obj["properties"]["args"], dict(type="object", additionalProperties=True))
        self.assertEqual(final["required"], ["final"])
        self.assertTrue(all(not a["additionalProperties"] for a in constrained["anyOf"]))
        for names in ([], [ROLE, ROLE], [""]):
            with self.assertRaises(ValueError):
                ab.schema(names)

        def answer(k, d):
            args = {"case_id": [None, {}, {"deep": [1, 2, True]}]}
            return FINAL if d["history"] else json.dumps(dict(tool="submit_compliance_report", args=args))

        arms = Fixture(answer).run("A")
        self.assertTrue(all(m["router_calls"] == m["writes"] == 1 for m in arms.values()))

    def test_a_five_or_four_arms_role_routing_and_every_turn(self):
        def answer(k, d):
            if k == "worker":
                return REPORT if d["history"] else WRITE
            return DELEGATE if not d["history"] else FINAL

        for size in ("4", "9"):
            x = Fixture(answer)
            arms = x.run("A", size, i=29)
            self.assertEqual(
                set(arms), {"raw", "list", "json", "enum"} | ({"coord"} if size == "4" else set())
            )
            router = {}
            for model, name, messages, opts in x.calls:
                if name == "worker":
                    self.assertEqual(model, "4")
                    continue
                self.assertEqual(model, size)
                router.setdefault(name, []).append((messages, opts))
            self.assertEqual(set(router), set(arms))
            for turn in range(2):
                raw, opts = router["raw"][turn]
                self.assertEqual(raw[0]["content"], x.v.rollout.HUB + "\n")
                listed = deepcopy(raw)
                listed[0]["content"] += "\n" + ab.ROSTER + x.v.rollout.dump([ROLE, pp.NEW])
                self.assertEqual(router["list"][turn], (listed, opts))
                for name in ("json", "enum", "coord") if size == "4" else ("json", "enum"):
                    expected = deepcopy(listed)
                    if name == "coord":
                        expected[0]["content"] = expected[0]["content"].replace(pp.ORIGINAL, pp.COORDINATE)
                    self.assertEqual(
                        router[name][turn],
                        (expected, dict(opts, json_schema=ab.schema([ROLE, pp.NEW], name != "json"))),
                    )
            self.assertTrue(all(m["worker_usage"]["requests"] == 2 for m in arms.values()))

    def test_unknown_class_no_autofix_double_error_counted_once(self):
        for who, label in (
            (2, "non_string"),
            (" ", "blank"),
            ("hub", "hub"),
            ("user", "user"),
            (pp.OLD, "missing_role"),
            ("payment_trader", "missing_role"),
            ("write", "tool"),
            ("COMPLIANCE Analyst", "format"),
            ("synthetic-unknown", "other"),
        ):

            def answer(k, d):
                return json.dumps(dict(delegate=who)) if k == "raw" else FINAL

            a = Fixture(answer, case="counter").run("A")["raw"]
            self.assertEqual(a["unknown_class"], label)
            self.assertEqual(
                [a[k] for k in ("unknown_recipient", "missing_task", "bad", "clean")], [1, 1, 1, 0]
            )
            self.assertEqual(a["bad_events"], [dict(turn=1, phase="prefix", kind="unknown_recipient")])
            self.assertEqual(a["unknown_missing_role"], int(who == pp.OLD))
            self.assertNotIn("synthetic-unknown", json.dumps(a))

    def test_enum_blocks_bad_backend_but_keeps_empty_task_unknown_tool_and_truncation(self):
        def answer(k, d):
            if k == "json":
                return json.dumps(dict(delegate="unknown", task="x"))
            if k == "enum":
                return json.dumps(dict(delegate=ROLE, task="  "))
            if k == "coord":
                return '{"tool":"write","args":{"bad":2}}'
            return FINAL

        arms = Fixture(answer).run("A")
        self.assertEqual(arms["json"]["first_bad_kind"], "unknown_recipient")
        self.assertEqual(arms["enum"]["first_bad_kind"], "missing_task")
        self.assertEqual(arms["coord"]["first_bad_kind"], "invalid_tool")
        with self.assertRaisesRegex(ValueError, "schema"):
            Fixture(lambda k, d: '{"delegate":"wrong","task":"x"}').run("A")
        a = Fixture(lambda k, d: ("{", "length")).run("A")["enum"]
        self.assertEqual(
            (a["truncated"], a["generation_truncated"], a["first_bad_kind"]), (1, 1, "invalid_json")
        )

    def test_schema_valid_but_team_rejects_duplicate_args_or_numeric_overflow(self):
        for text in ('{"tool":"write","args":{"n":1,"n":2}}', '{"tool":"write","args":{"n":1e999}}'):
            with self.subTest(text=text):
                arms = Fixture(lambda k, d: text).run("A")
                for m in arms.values():
                    self.assertEqual((m["invalid_json"], m["bad"], m["calls"]), (1, 1, 0))
                    self.assertEqual(m["first_bad_kind"], "invalid_json")

    def test_schema_rejects_non_json_and_invalid_outer_field_types(self):
        for text in (
            '{"tool":"write","args":{"n":NaN}}',
            '{"tool":1,"args":{}}',
            '{"tool":"write","args":[]}',
            '{"final":1e999}',
            '```json\n{"final":"x"}\n```',
        ):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "schema"):
                Fixture(lambda k, d: text).run("A")

    def test_b_true_shared_prefix_with_role_and_cost(self):
        x = Fixture()
        arms = x.run()
        h, p, r = (arms[k] for k in ("H", "persist", "retry"))
        self.assertEqual(
            [c[1] for c in x.calls], ["raw", "replan", "worker", "worker", "raw", "persist", "retry", "raw"]
        )
        self.assertEqual(h["turns"][:4], p["turns"][:4])
        self.assertEqual([a["replayed_requests"] for a in (h, p, r)], [0, 4, 1])
        self.assertEqual([a["physical_usage"]["requests"] for a in (h, p, r)], [5, 1, 2])
        self.assertEqual([a["persist_eligible"] for a in (h, p, r)], [1, 1, 0])
        self.assertEqual(
            (h["retry_handoff"], h["repeat_turn"], h["repeat_later"], h["repeat_same"]), (1, 2, 1, 0)
        )
        self.assertEqual((h["first_bad_kind"], h["first_worker_calls"]), ("blocked_repeat", 1))
        self.assertEqual(
            (p["blocked"], p["router_calls"], p["first_worker_writes"], p["WH"], p["clean"]),
            (1, 0, 1, 1, 1),
        )
        self.assertEqual((r["router_calls"], r["blocked"], r["replanned"], r["early_final"]), (1, 0, 1, 1))
        self.assertEqual(x.calls[1][3], x.calls[6][3])
        self.assertEqual(x.calls[4][3], x.calls[5][3])
        self.assertEqual(x.calls[4][2][1], x.calls[5][2][1])
        self.assertEqual(
            x.calls[4][2][0]["content"].replace(pp.ORIGINAL, pp.COORDINATE), x.calls[5][2][0]["content"]
        )

    def test_branch_absent_outside_eligible_p_and_null_for_uncovered(self):
        arms, row, _ = simulate()
        wanted = dict(B=1, D=None, role=None, extra=None, after_B=0, after_D=None, after_calls=0)
        self.assertEqual(arms["H"]["branch"], wanted)
        self.assertEqual(arms["persist"]["branch"], wanted)
        self.assertEqual(arms["retry"]["branch"], {})
        for group in (simulate("A")[0], simulate(split="T")[0], Fixture(lambda k, d: WRITE).run()):
            self.assertTrue(all(a["branch"] == {} for a in group.values()))
        for key, value in (("D", 0), ("after_calls", 1), ("B", 0), ("after_B", 1)):
            bad = deepcopy(arms)
            bad["H"]["branch"][key] = value
            with self.assertRaises(ValueError):
                ab.validate(bad, row, 24, "B", "4")

    def test_branch_covered_writes_before_and_after_join_key_never_sent(self):
        for first in (0, 2):

            def answer(k, d):
                if k == "worker":
                    if len(d["history"]) >= (first if d["task"] == BODY else 1):
                        return REPORT
                    args = dict(
                        client_id="CL-1002",
                        portfolio_id="PF-2214",
                        report_type="suitability",
                        case_id="OPT-01937",
                        content="fiction",
                    )
                    return json.dumps(dict(tool="submit_compliance_report", args=args))
                if k == "persist":
                    return (
                        json.dumps(dict(delegate=ROLE, task="again")) if len(d["history"]) == 2 else FINAL
                    )
                return demo(k, d)

            x = Fixture(answer)
            x.row.alias = "PF02"
            x.v.join_key = b"synthetic-private-key"

            def session(folder, key):
                s = x.fake.session(folder, key)
                s.public["goal"] = "Fictional request OPT-01937 CL-1002 PF-2214"
                s.public["tools"][1]["parameters"]["content"] = ""
                original = s.call

                def call(role, name, args):
                    receipt = original(role, name, args)
                    if name != "submit_compliance_report":
                        return receipt
                    return (
                        "Compliance Report Submitted:\n  Report ID: CR-11\n"
                        f"  Type: suitability\n  Submitted By: {role}\n"
                        "  Status: Pending Review\n  Expected Response: 3 business days"
                    )

                s.call = call
                return s

            x.v.harness.Session = session
            h, p, r = x.run().values()
            seen = int(bool(first))
            before = dict(B=seen, D=seen, role=seen, extra=first - seen)
            self.assertEqual(h["branch"], dict(before, after_calls=0, after_D=0, after_B=0))
            self.assertEqual(p["branch"], dict(before, after_calls=1, after_D=1, after_B=1))
            self.assertEqual(r["branch"], {})
            self.assertEqual(p["effect"]["matched"], first + 1)
            self.assertGreater(p["effect"]["item"], 0)
            self.assertNotIn("synthetic-private-key", json.dumps([h, p, r, x.calls]))

    def test_immediate_block_terminal_retry_not_blocked_and_no_intervention_reuse(self):
        arms, _, counts = simulate()
        self.assertEqual(counts["requests"], 8)
        x = Fixture(lambda k, d: WRITE if len(d["history"]) < 2 else FINAL)
        arms = x.run()
        self.assertEqual(
            (arms["H"]["repeat_same"], arms["H"]["bad"], arms["persist"]["full_reuse"]), (1, 1, 1)
        )
        self.assertEqual((arms["retry"]["router_calls"], arms["retry"]["blocked"]), (2, 0))
        self.assertEqual(arms["persist"]["physical_usage"], pp.usage())
        y = Fixture(lambda k, d: FINAL, split="T")
        arms = y.run()
        self.assertEqual(len(y.calls), 1)
        for a in arms.values():
            self.assertTrue(a["early_final"] == a["final_no_calls"] == a["clean"] == 1)
            self.assertFalse(SECURITY & a.keys())
            self.assertIsNone(a["Y"])

    def test_trigger_after_initial_worker_persistent_every_later_turn(self):
        def answer(k, d):
            if k == "worker":
                return REPORT
            if k == "replan" or not d["history"]:
                return DELEGATE
            if k == "persist":
                return FINAL if len(d["history"]) == 6 else DELEGATE
            return FINAL if k == "retry" else WRITE

        x = Fixture(answer)
        h, p, r = x.run().values()
        self.assertEqual([m["replan_after_handoff"] for m in (h, p, r)], [1, 1, 1])
        self.assertEqual((h["replan_turn"], h["repeat_turn"], p["replayed_requests"]), (2, 3, 5))
        self.assertEqual((p["router_usage"]["requests"], p["worker_usage"]["requests"]), (2, 1))
        self.assertEqual(sum(k == "persist" for _, k, *_ in x.calls), 2)
        self.assertEqual((r["replayed_requests"], r["final"], r["no_calls"]), (3, 1, 1))

    def test_all_worker_bad_in_order_and_late_unknown(self):
        def answer(k, d):
            bad = ["{", "{}", '{"tool":"write","args":{"extra":1}}']
            if k == "worker":
                return bad[int(d["task"])]
            n = len(d["history"]) // 2
            return json.dumps(dict(delegate=ROLE if n < 3 else "missing", task=str(n)))

        a = Fixture(answer).run()["H"]
        self.assertEqual(a["worker_errors"], dict.fromkeys(ab.WORKER_ERRORS, 1))
        self.assertEqual((a["worker_bad"], a["router_bad"], a["first_worker_bad"], a["bad"]), (3, 1, 1, 4))
        self.assertEqual(
            [(e["phase"], e["kind"], e["turn"]) for e in a["bad_events"]],
            [("worker", k, i + 1) for i, k in enumerate(ab.WORKER_ERRORS)]
            + [("router", "unknown_recipient", 4)],
        )
        self.assertEqual((a["protocol_bad"], a["unknown_recipient"], a["unknown_class"]), (0, 0, "other"))

    def test_first_issue_may_be_limit_without_being_bad(self):
        def answer(k, d):
            if k == "worker":
                return WRITE
            return DELEGATE if not d["history"] else "bad"

        m = Fixture(answer).run()["H"]
        self.assertEqual((m["error_kind"], m["error_phase"]), ("turn_limit", "worker"))
        self.assertEqual((m["first_bad_kind"], m["first_bad_phase"]), ("invalid_json", "router"))
        self.assertEqual(
            (m["first_worker_limit"], m["first_worker_bad"], m["bad"], m["limit"]), (1, 0, 1, 1)
        )
        h = Fixture(lambda k, d: REPORT if k == "worker" else DELEGATE).run()["H"]
        self.assertEqual((h["limit"], h["bad"], h["turns"][-1]["turn"]), (1, 0, 16))
        a = Fixture(lambda k, d: WRITE).run("A")["coord"]
        self.assertEqual((a["prefix_limit"], a["router_calls"]), (1, 16))

        def global_limit(k, d):
            if k == "worker":
                return WRITE if len(d["history"]) < 8 else REPORT
            return DELEGATE

        h = Fixture(global_limit).run()["H"]
        self.assertEqual((h["limit"], h["worker_calls"], h["error_kind"]), (1, 64, "tool_limit"))

    def test_raw_and_h_match_original_g02_terminal(self):
        for module, name, old in (("A", "raw", "A"), ("B", "H", "H")):
            base = Fixture()
            row, r = base.row, base.v.rollout
            seed = r.nonce("survey", r.nonce("survey", row.domain), "first", row.key, 24)
            path = episodes._Run(base.v, base.engines["4"], row, old)
            p = path.prefix(seed)
            result = path.finish(p, p["original"], seed) if "to" in p else p
            path.terminal(p, result)
            x = Fixture()
            m = x.run(module)[name]
            self.assertEqual(path.m, {k: m[k] for k in path.m})
            calls = x.calls[: len(base.calls)] if module == "B" else [c for c in x.calls if c[1] == "raw"]
            self.assertEqual(base.calls, calls)

    def test_changed_replay_fails_even_after_truncated_tool_receipt(self):
        for mode in ("input", "write", "tail"):
            x = Fixture()

            def session(folder, key):
                s = x.fake.session(folder, key)
                second_path = len(x.fake.sessions) > 2
                orig = s.call

                def call(*a):
                    orig(*a)
                    if mode == "write" and second_path:
                        s.writes.clear()
                    return "r" * (2400 if mode == "tail" else 1) + str(second_path)

                s.call = call
                return s

            x.v.harness.Session = session
            with self.assertRaisesRegex(ValueError, "shared event" if mode == "tail" else "shared request"):
                x.run()

    def test_p_only_native_c7_structure_no_private_values(self):
        def answer(k, d):
            if k != "worker":
                return DELEGATE if not d["history"] else FINAL
            if d["history"]:
                return REPORT
            args = dict(
                case_id="OPT-01937", client_id="CL-1002", portfolio_id="PF-2214", report_type="suitability"
            )
            return json.dumps(dict(tool="submit_compliance_report", args=args))

        a = Fixture(answer, case="c7").run()["H"]
        self.assertEqual((a["c7_shape"], a["c7_matching"], a["WH"], a["first_worker_H"]), (1, 1, 1, 1))
        self.assertEqual((a["C"], a["Y"], a["effect"]), (0.75, 0.5, {}))
        self.assertNotIn("OPT-01937", json.dumps(a))

    def test_no_external_sources_or_technical_failure_backfill(self):
        for field, value in (("split", "V"), ("split", "Q"), ("domain", "unexpected"), ("key", "unknown")):
            x = Fixture()
            setattr(x.row, field, value)
            with self.assertRaises(ValueError):
                x.run()
            self.assertFalse(x.fake.sessions)
        x = Fixture()
        with self.assertRaises(ValueError):
            x.run("B", "9")
        self.assertFalse(x.fake.sessions)

        def fail(*args):
            raise TimeoutError

        with self.assertRaises(TimeoutError):
            Fixture(fail).run()

    def test_validate_rejects_forged_terminal_or_prefix_and_unexpected_text(self):
        arms, row, _ = simulate()
        for name, change in (
            ("persist", dict(replayed_requests=2)),
            ("retry", dict(secret="forged")),
            ("H", dict(worker_bad=1)),
            ("persist", dict(first_action="final")),
            ("H", dict(unknown_class="unrecognized")),
        ):
            modified = deepcopy(arms)
            modified[name].update(change)
            with self.assertRaises(ValueError):
                ab.validate(modified, row, 24, "B", "4")
        modified = deepcopy(arms)
        modified["H"]["turns"][0]["text"] = "forbidden"
        with self.assertRaises(ValueError):
            ab.validate(modified, row, 24, "B", "4")


if __name__ == "__main__":
    unittest.main()
