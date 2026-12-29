"""合成 CPU。只用冻结团队代码、内存假库和脚本响应，不加载真实模型/题目。"""

import json
import unittest
from types import SimpleNamespace as NS

import acquire44
import guided
import test_acquire44
from test_episodes import BODY, RECEIPT, ROLE, SECRET
from test_trial_n import (
    BAD,
    DELEGATE,
    FINAL,
    FINAL2,
    NEW,
    OTHER,
    REPORT,
    WRITE,
    synthetic,
)

import forecast6 as fc
import study6


def answer(pick):
    return json.dumps({**dict.fromkeys(fc._RATINGS, 1), "pick": pick})


def script(alias, outputs, choose):
    x = synthetic(alias, outputs)
    x.judges = []

    def wrap(size, meter):
        def generate(messages, **opts):
            if opts.get("json_schema") != fc._SCHEMA:
                return meter.generate(messages, **opts)
            assert len(x.calls) == 2 and len(x.fake.sessions) == 2
            assert all(s.closed and not s.actions and s.scored is None for s in x.fake.sessions)
            wire = json.dumps(messages)
            assert all(t not in wire for t in (SECRET, RECEIPT, alias, x.row.key, "synthetic-reply"))
            prompt, data = messages[0]["content"], json.loads(messages[1]["content"])
            assert set(data) == {"coordinator", "left", "right"}
            initial = data["coordinator"]
            assert set(initial) == {"system", "observation"}
            assert initial["system"] == x.calls[0][2][0]["content"]
            assert initial["observation"] == json.loads(x.calls[0][2][1]["content"])
            assert opts["mode"] == "base" and opts["temperature"] == 0.0
            x.judges.append((size, prompt, data, opts))
            pick = choose(size, data, prompt)
            if pick == "context":
                raise ValueError("无可用上下文，最长 32768 token")
            cut = pick == "cut"
            return {
                "text": answer(pick) if pick != "bad" else "{}",
                "finish_reason": "length" if cut else "eos",
                "prompt_ids": [1, 2],
                "generated_ids": range(128 if cut else 2),
            }

        return acquire44.Synthetic(NS(generate=generate))

    x.meters = {size: wrap(size, meter) for size, meter in x.meters.items()}
    return x


def execute(x, side="A4", phase="screen", i=1):
    job = (side, x.row.alias, i, phase)
    try:
        d = fc.execute(x.v, x.meters, {x.row.alias: x.row}, job)
    finally:
        assert all(s.closed for s in x.fake.sessions)
    assert next(x.todo, None) is None
    fc.validate(json.loads(json.dumps(d)), job)
    s, b = fc.summary([d]), fc.brief([d])
    for obj, limit in ((d, 3000), (s, 200), (b, 80)):
        study6.numeric(obj, limit)
        assert all(t not in json.dumps(obj) for t in (SECRET, RECEIPT, BODY, ROLE, x.row.key, "synthetic"))
    for m in ("static", "simple", "ref", "cross"):
        assert s[m + "_gain"] == s[m + "_rescue"] - s[m + "_cost"]
        assert s[m + "_gain"] == s["coin_B"] - s[m + "_B"]
    return d, s


def prefer_b(size, data, prompt):
    return "right" if data["left"] == json.loads(DELEGATE) else "left"


def fork(a, b, *, alias="PD01", i=1, phase="screen", second=OTHER, choose=prefer_b, missing=False):
    t = fc._TAILS[phase]
    assert len(a) == len(b) == t
    outputs = [DELEGATE, second] + [DELEGATE, REPORT, FINAL] * (1 + int(i == 0))
    for h in (0, 1):
        for f in range(t // 2):
            first = (i + f + h) % 2
            for j in (first, 1 - first):
                value = (a, b)[j][h * (t // 2) + f]
                if value == "cut":
                    outputs.extend([(WRITE, "length"), FINAL])
                else:
                    outputs.extend(([WRITE] if value else []) + [REPORT, FINAL])
    x = script(alias, outputs, choose)
    change = x.change

    def custom(s):
        change(s)
        finish = s.finish

        def score(**kw):
            result = finish(**kw)
            result.update(C=float(bool(s.writes)), Y=None if missing and not s.writes else 0.5)
            return result

        s.finish = score

    x.change = custom
    d, summary = execute(x, phase=phase, i=i)
    return x, d, summary


class TestForecast(unittest.TestCase):
    def test_all_panels_frozen_first_draw_replay_and_same_terminal(self):
        for alias in sorted(fc.trial_n.PANEL):
            for side in ("A4", "A9"):
                with self.subTest(alias=alias, side=side):
                    x = script(alias, [FINAL] * 4, None)
                    d, s = execute(x, side=side, i=0)
                    self.assertEqual(len(x.calls), 4)
                    self.assertEqual(x.calls[0], x.calls[2])
                    self.assertEqual(x.calls[2], x.calls[3])
                    self.assertNotEqual(x.calls[0][-1]["seed"], x.calls[1][-1]["seed"])
                    self.assertEqual([c[0] for c in x.calls], [side[-1]] * 4)
                    self.assertEqual(sum(bool(t.scored) for t in x.fake.sessions), 11 + 8)
                    self.assertEqual((s["same"], s["resolved"], s["diff"]), (1, 0, 0))
                    self.assertEqual((d["repeat"], d["replay"]), (1, 1))
                    self.assertFalse(fc.signal(d) or fc.strong(d))

    def test_decide_before_execution_independent_streams_business_loss(self):
        x, d, s = fork([1] * 4, [0] * 4)
        self.assertEqual([t[0] for t in x.judges], ["9", "9"])
        self.assertEqual(
            (x.judges[0][2]["left"], x.judges[1][2]["left"]), (json.loads(OTHER), json.loads(DELEGATE))
        )
        self.assertEqual((s["same_recipient"], s["body"], s["same_text"]), (1, 1, 0))
        self.assertEqual((s["resolved"], s["first"], s["order_split"]), (1, 0, 0))
        self.assertEqual(
            (s["coin_B"], s["static_gain"], s["cross_gain"], s["simple_gain"]), (0.5, 0.5, 0.5, -0.5)
        )
        self.assertEqual((s["static_loss"], s["static_C_loss"], s["static_C_delta"]), (0.5, 0.5, -0.5))
        self.assertEqual((s["static_WB_gain"], s["static_fewer"], s["static_writes"]), (0.5, 0.5, 0))
        self.assertTrue(fc.signal(d) and fc.strong(d))
        self.assertEqual((s["static_both_lower"], s["simple_both_higher"]), (1, 1))
        self.assertEqual((s["static_gain2"], s["simple_vs_static2"], s["static_body"]), (0.25, 1, 0.5))
        nonce = x.v.rollout.nonce
        root = nonce("G06-first", 11, "screen", "PD01", "4", 1)
        expected = {
            nonce(nonce(root, "tail", h, f, j), "worker", 0, 0)
            for h in (0, 1)
            for f in (0, 1)
            for j in (0, 1)
        }
        seen = [
            opts["seed"]
            for _, k, msg, opts in x.calls[5:]
            if k == "worker" and not json.loads(msg[1]["content"])["history"]
        ]
        self.assertEqual(len(seen), 8)
        self.assertEqual(set(seen), expected)
        # 数据复用不能把两半和每条续流当独立请求。
        self.assertEqual(fc.brief([d] * 3)["n"], 3)
        self.assertEqual(fc.brief([d] * 3)["static_gain"], 0.5)
        self.assertEqual(fc.summary([d] * 3)["static_gain"], 1.5)

    def test_crossfit_scores_only_opposite_half_and_retains_same_action_noise(self):
        for second in (OTHER, DELEGATE):
            x, d, s = fork([1, 1, 0, 0], [0, 0, 1, 1], second=second)
            self.assertEqual(s["cross_gain"], -0.5)
            self.assertEqual(s["static_gain"], 0)
            self.assertEqual(s["gap_product"] + s["noise_product"], -1)
            self.assertFalse(fc.strong(d))
            self.assertEqual(fc.signal(d), second == OTHER)
            self.assertEqual(len(x.judges), 2 if second == OTHER else 0)
        _, d, s = fork([0, 0, 0, 0], [1, 1, 1, 1], second=NEW)
        self.assertTrue(fc.signal(d) and fc.strong(d))
        self.assertEqual((s["recipient"], s["same_text"], s["same_recipient"]), (1, 1, 0))
        self.assertEqual((s["static_gain"], s["cross_gain"]), (-0.5, 0.5))

    def test_no_judge_retries_when_order_splits_vote_fails_or_ties(self):
        cases = {
            "left": "order_split",
            "tie": "tie",
            "bad": "malformed",
            "context": "no_room",
            "cut": "vote_cut",
        }
        for pick, k in cases.items():
            with self.subTest(pick=pick):
                x, _, s = fork([1] * 4, [0] * 4, choose=lambda *_, pick=pick: pick)
                self.assertEqual(len(x.judges), 2)
                self.assertEqual((s[k], s["resolved"], s["static_B"], s["static_gain"]), (1, 0, 0.5, 0))

    def test_independent_streams_and_reference_comparison_in_transfer_stress(self):
        prior = set()
        for phase in ("screen", "fresh", "transfer", "stress"):
            t = 4 if phase in ("screen", "fresh") else 8

            def chooser(size, data, prompt):
                b = prefer_b(size, data, prompt)
                if size == "4" or prompt.startswith(fc._STRESS):
                    return "left" if b == "right" else "right"
                return b

            x, d, s = fork([1] * t, [0] * t, phase=phase, choose=chooser)
            seeds = {c[-1]["seed"] for c in x.calls + x.judges}
            self.assertFalse(seeds & prior)
            prior |= seeds
            self.assertEqual(d["tails"], t)
            self.assertEqual(len(x.judges), t // 2)
            self.assertEqual(
                (s["opposite_pick"], s["static_gain"], s["ref_gain"]),
                (1, -0.5, 0.5) if t == 8 else (0, 0.5, 0.5),
            )
            self.assertEqual({j[0] for j in x.judges}, {"4", "9"} if phase == "transfer" else {"9"})

    def test_invalid_and_cut_not_deleted_and_no_projection_of_unknown(self):
        for invalid in (BAD, (WRITE, "length")):
            x = script("PD02", [invalid, FINAL, invalid], None)
            d, s = execute(x)
            self.assertEqual((s["invalid"], s["guarded"], s["coin_bad"], s["static_bad"]), (1, 1, 0.5, 0))
            self.assertFalse(fc.signal(d))
            self.assertEqual(s["coin_cut"], 0.5 if isinstance(invalid, tuple) else 0)
        for missing in (True, False):
            _, _, s = fork([1] * 4, [0 if missing else "cut"] * 4, missing=missing)
            self.assertEqual((s["static_loss"], s["static_unclear"], s["static_unknown"]), (0, 0.5, 0.5))
            self.assertEqual((s["static_Y_n"], s["static_cut"]), (0, 0) if missing else (1, 1))
            self.assertEqual((s["static_state_unknown"], s["pair_unknown_item"]), (1, 1))

    def test_tool_final_kind_worker_limit_and_router_harm(self):
        tool = '{"tool":"submit_compliance_report","args":{}}'
        for a, b, relation in ((WRITE, FINAL, "kind"), (WRITE, tool, "tool"), (FINAL, FINAL2, "final")):
            outcomes = [a, b, a] + [FINAL] * (int(a == WRITE) * 5 + int(b == tool) * 4)
            x = script("PD02", outcomes, prefer_b)
            _, s = execute(x)
            self.assertEqual(s[relation], 1)
            self.assertEqual(s["coin_WB"], 0)
            self.assertEqual(s["coin_B"], {"kind": 0.5, "tool": 1, "final": 0}[relation])
        tail = [WRITE] * 10 + [FINAL]
        outputs = [DELEGATE, DELEGATE, DELEGATE] + tail * 9
        x = script("PD02", outputs, None)
        _, s = execute(x)
        self.assertEqual((s["coin_limit"], s["coin_writes"], s["coin_WB"]), (1, 10, 1))

    def test_reject_wrong_scope_hidden_drift_backend_drift_and_extra_fields(self):
        x = script("PD01", [], None)
        for job in (
            ("A8", "PD01", 0, "screen"),
            ("A4", "PD01", True, "screen"),
            ("A4", "PD05", 0, "screen"),
            ("A4", "PF01", 0, "transfer"),
            ("A4", "PD01", 0, "other"),
        ):
            with self.assertRaises(ValueError):
                fc.execute(x.v, x.meters, {}, job)
        x.row.split = "T"
        with self.assertRaises(ValueError):
            execute(x)
        self.assertFalse(x.calls or x.fake.sessions)
        x = script("PD01", [FINAL, FINAL], None)
        x.change = lambda s: s._private.update(sequence=len(x.fake.sessions))
        with self.assertRaisesRegex(ValueError, "request drift"):
            execute(x)
        self.assertFalse(x.judges or any(s.scored for s in x.fake.sessions))
        x = script("PD01", [FINAL, FINAL, FINAL2], None)
        with self.assertRaisesRegex(ValueError, "first draw drift"):
            execute(x)
        _, d, _ = fork([1] * 4, [0] * 4)
        for k, value in (
            ("trace", 1),
            ("body", False),
            ("a1_WB", 3),
            ("p0_down", 0),
            ("vote_ab", 0),
            ("p0_unknown", 1),
            ("a1_C", float("nan")),
            ("repeat", 1),
        ):
            with self.assertRaises(ValueError):
                fc.validate({**d, k: value}, ("A4", "PD01", 1, "screen"))

    def test_real_meter_prompt_replay_dual_stop_and_router_worker_signature(self):
        # 冻结 Engine + guided.Meter，仅伪造 tokenizer 和本机服务的内存返回。
        x = synthetic("PD04", [])
        meters = {size: guided.Meter(test_acquire44.TestBackend.frozen()) for size in ("4", "9")}
        root = x.v.rollout.nonce("G06-first", 11, "screen", "PD04", "9", 1)
        alternate = x.v.rollout.nonce(x.v.rollout.nonce(root, "draw", 1), "router", 0)
        calls = []
        for size, meter in meters.items():
            engine = meter.engine

            def template(messages, **kw):
                payload = json.loads(messages[-1]["content"])
                if "coordinator" in payload:
                    return [1, 2, 5 if payload["left"] == json.loads(DELEGATE) else 6]
                if "task" in payload:
                    return [1, 2, 3]
                return [1, 2, 4 if payload["history"] else 2]

            def server(role, body, size=size):
                opts = body["sampling_params"]
                self.assertEqual((role, opts["stop_token_ids"], opts["no_stop_trim"]), ("base", [8, 9], True))
                kind = body["input_ids"][-1]
                self.assertEqual(size, "4" if kind == 3 else "9")
                self.assertEqual(opts["max_new_tokens"], 128 if kind in (5, 6) else 2048)
                self.assertEqual("json_schema" in opts, kind != 3)
                if kind in (5, 6):
                    self.assertEqual(json.loads(opts["json_schema"]), fc._SCHEMA)
                    self.assertTrue(all(s.scored is None for s in x.fake.sessions))
                code = 7 if kind == 2 and opts["sampling_seed"] == alternate else kind
                calls.append(code)
                stop = 8 + code % 2
                return {
                    "output_ids": [code, stop],
                    "meta_info": {
                        "finish_reason": {"type": "stop", "matched": stop},
                        "prompt_tokens": 3,
                        "output_token_logprobs": [(0.0, code, ""), (0.0, stop, "")],
                    },
                }

            engine.tokenizer.apply_chat_template = template
            engine.tokenizer.decode = lambda ids, **kw: {
                2: DELEGATE,
                3: REPORT,
                4: FINAL,
                5: answer("right"),
                6: answer("left"),
                7: OTHER,
            }[ids[0]]
            engine._servers.generate = server
        x.meters = meters
        _, s = execute(x, side="A9")
        self.assertEqual(s["resolved"], 1)
        self.assertEqual(calls, [2, 7, 6, 5, 2] + [3, 4] * 9)
        self.assertEqual(meters["4"].counts["requests"], 9)
        self.assertEqual(meters["9"].counts["requests"], 14)


if __name__ == "__main__":
    unittest.main()
