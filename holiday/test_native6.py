"""仅脚本引擎、合成题、内存 SQLite 和冻结 Team。无模型、实际题、标签或远端请求。"""

import json
import re
import unittest
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import patch

import acquire44
import guided
import prefix_probe as pp
import test_acquire44
from test_episodes import BODY, RECEIPT, ROLE, SECRET
from test_fork05 import DELEGATE, FINAL, FINAL2, OTHER, REPORT, WRITE, fixture

import native6 as n

NEW = DELEGATE.replace(ROLE, pp.NEW)
TOOL = '{"tool":"submit_compliance_report","args":{}}'
BAD = '{"tool":"missing","args":{}}'
NOTE = '{"finding":"synthetic-advice","recommendation":"synthetic-repair"}'
JOB = ("A4", "PF01", 1, "screen")


class Script:
    def __init__(self, actions=None, *, job=JOB, worker=None, router=None, review=None):
        self.job = job
        x = self.x = fixture()
        alias = x.row.alias = job[1]
        x.row.domain = "finance" if alias.startswith("PF") else "daily_life"
        keys = [None] * 4
        keys[int(alias[-1]) - 1] = x.row.key
        x.v.harness._manifest = lambda domain, target: {"P": keys}
        x.v.join_key = bytes(32)
        self.calls = []
        self.last = None
        self.actions = actions or {}
        self.worker = worker or (lambda state: REPORT)
        self.router = router or (lambda state: FINAL)
        self.review = review or (lambda a, j: NOTE)
        self.meters = {s: acquire44.Synthetic(NS(generate=self.engine(s))) for s in "49"}

    def engine(self, size):
        def generate(messages, **opts):
            assert SECRET not in json.dumps(messages)
            system, data = messages[0]["content"], json.loads(messages[1]["content"])
            schema = opts.get("json_schema")
            if schema == n.NOTE_SCHEMA:
                a, j = next((a, j) for a in n.REVIEW for j in (0, 1) if system == n.NOTE + n.REVIEW[a][j])
                self.last = a
                kind = "review"
                response = self.review(a, j)
            elif "draft" in data:
                kind = self.last
                response = self.actions.get(kind, FINAL)
            elif not data["history"] and "request" in data:
                kind = "raw"
                response = self.actions.get(kind, FINAL)
            elif "request" in data:
                kind = "router"
                response = self.router(data)
            else:
                kind = "worker"
                response = self.worker(data)
            if kind not in ("router", "worker"):
                assert all(not s.actions and not s.writes and s.scored is None for s in self.x.fake.sessions)
                assert RECEIPT not in str(messages)
            else:
                assert (
                    "draft" not in data
                    and "first_note" not in data
                    and "synthetic-advice" not in str(messages)
                )
            self.calls.append((size, kind, deepcopy(messages), deepcopy(opts)))
            response = response() if callable(response) else response
            txt, reason = response if type(response) is tuple else (response, "eos")
            return dict(
                text=txt,
                finish_reason=reason,
                prompt_ids=range(32766 if reason == "context" else 3),
                generated_ids=range(opts["max_new_tokens"] if reason == "length" else 2),
            )

        return generate

    def run(self):
        x = self.x
        try:
            d = n.execute(x.v, self.meters, {x.row.alias: x.row}, self.job)
        finally:
            assert all(s.closed for s in x.fake.sessions)
        wire = json.dumps(d, allow_nan=False)
        for needle in (SECRET, RECEIPT, ROLE, BODY, x.row.key, "synthetic", "finding"):
            assert needle not in wire
        n.validate(json.loads(wire), self.job)
        for z, limit in ((d, 3000), (n.summary([d]), 200), (n.brief([d]), 80)):
            assert 0 < len(z) <= limit
            assert all(
                re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,63}", k) and type(v) in (int, float)
                for k, v in z.items()
            )
        return d


class TestNative(unittest.TestCase):
    def test_all_eight_positions_two_routers_two_editors_and_real_meter_layout(self):
        for alias in sorted(n.PANEL):
            for side in ("A4", "A9"):
                for phase in n.EDITORS:
                    with self.subTest(alias=alias, side=side, phase=phase):
                        z = Script(
                            dict(raw=DELEGATE, rewrite=NEW, open=WRITE, fixed=FINAL),
                            job=(side, alias, 0, phase),
                        )
                        d = z.run()
                        self.assertEqual(len(z.calls), 11 + 2 * 5 + 2)
                        self.assertEqual(z.calls[0], z.calls[1])
                        natural = json.loads(z.calls[0][2][1]["content"])
                        original = z.calls[0][2][0]["content"]
                        for model, kind, messages, opts in z.calls:
                            state = json.loads(messages[1]["content"])
                            self.assertEqual(opts["mode"], "base")
                            self.assertEqual(opts["temperature"], 0.7)
                            self.assertEqual(opts["max_new_tokens"], 256 if kind == "review" else 2048)
                            if kind in ("worker", "router", "raw"):
                                self.assertEqual(model, "4" if kind == "worker" else side[1])
                                self.assertEqual("json_schema" in opts, kind != "worker")
                                continue
                            self.assertEqual(model, n.EDITORS[phase])
                            self.assertEqual(state["draft"], DELEGATE)
                            self.assertEqual({k: state[k] for k in natural}, natural)
                            if kind == "review":
                                self.assertEqual(state["coordinator_instructions"], original)
                                self.assertNotIn("second_note", state)
                            else:
                                self.assertEqual(messages[0]["content"], original + n.COMMIT)
                                self.assertEqual(state["first_note"], state["second_note"])
                                self.assertEqual(opts["json_schema"], z.calls[0][3]["json_schema"])
                        self.assertEqual(d["rewrite_recipient"], 1)
                        self.assertEqual(d["open_tool"], 1)
                        self.assertEqual(d["fixed_final"], 1)
                        self.assertEqual(d["fixed_0_handoff"], 0)
                        self.assertEqual(d["open_0_B"], 1)
                        self.assertEqual(d["open_0_WB"], 0)
                        self.assertEqual(d["raw_1_handoff"], 1)
                        self.assertTrue(n.signal(d) and n.strong(d))
                        self.assertEqual(sum(s.scored is True for s in z.x.fake.sessions), 10 + 8)

    def test_independent_streams_and_paired_tails_including_identical_actions(self):
        actions = dict.fromkeys(n.ARMS, DELEGATE)
        seen = set()
        for phase in n.EDITORS:
            z = Script(actions, job=("A9", "PF04", 1, phase))
            d = z.run()
            streams = [opts["seed"] for _, kind, _, opts in z.calls if kind == "worker"]
            self.assertEqual(len(streams), 8)
            self.assertEqual(len(set(streams)), 8 if phase == "stress" else 2)
            all_seeds = {opts["seed"] for _, _, _, opts in z.calls}
            self.assertFalse(all_seeds & seen)
            seen.update(all_seeds)
            self.assertFalse(n.signal(d) or n.strong(d))
            self.assertEqual(sum(s.scored is True for s in z.x.fake.sessions), 9 + 8)
            self.assertEqual(d["raw_budget"], 2048)
            self.assertEqual([d[a + "_budget"] for a in n.ARMS[1:]], [2560] * 3)

    def test_duplicate_action_noise_cannot_trigger_expansion(self):
        def varied():
            answers = iter([WRITE, REPORT, REPORT, REPORT, REPORT] * 2)
            return lambda _: next(answers)

        actions = dict.fromkeys(n.ARMS, DELEGATE)
        d = Script(actions, worker=varied(), job=("A4", "PD04", 1, "stress")).run()
        self.assertEqual(sum(d[f"{a}_0_B"] for a in n.ARMS), 1)
        self.assertFalse(n.signal(d))
        self.assertEqual(n.summary([d])["open_vs_fixed_pairs"], 0)
        with self.assertRaisesRegex(ValueError, "paired duplicate drift"):
            Script(actions, worker=varied()).run()

    def test_truncated_reviews_are_masked_no_extra_attempts(self):
        for mode in ("length", "context"):
            z = Script(
                dict(open=DELEGATE), review=lambda a, j, mode=mode: (NOTE, mode) if a == "open" else NOTE
            )
            d = z.run()
            self.assertEqual((d["open_review_cut"], d["open_review_missing"]), (2, 2))
            self.assertEqual(d["open_0_handoff"], 1)
            self.assertEqual(sum(kind == "review" for _, kind, *_ in z.calls), 6)
            prompt = next(json.loads(msgs[1]["content"]) for _, kind, msgs, _ in z.calls if kind == "open")
            self.assertIsNone(prompt["first_note"])
            self.assertIsNone(prompt["second_note"])
        d = Script(review=lambda a, j: NOTE.replace("synthetic-advice", " ")).run()
        self.assertEqual((d["fixed_review_missing"], d["fixed_review_cut"]), (2, 0))
        with self.assertRaisesRegex(ValueError, "schema mismatch"):
            Script(review=lambda a, j: '{"finding":"test"}').run()

    def test_no_handoff_invalid_arguments_duplicated_key_numeric_overflow_and_cut(self):
        for invalid in [
            BAD,
            DELEGATE.replace(BODY, " "),
            WRITE.replace("{}", '{"wrong":0}'),
            TOOL.replace("{}", '{"case_id":1,"case_id":2}'),
            TOOL.replace("{}", '{"case_id":1e999}'),
            (WRITE, "length"),
            (WRITE, "context"),
        ]:
            with self.subTest(invalid=invalid):
                z = Script(dict(raw=invalid, open=WRITE, fixed=FINAL2, rewrite=FINAL))
                d = z.run()
                self.assertEqual(d["raw_valid"], 0)
                self.assertEqual(d["raw_1_bad"], 1)
                self.assertEqual(d["raw_0_empty"], 1)
                self.assertEqual(d["raw_0_handoff"], 0)
                self.assertEqual(d["raw_first_cut"], int(type(invalid) is tuple))
                self.assertEqual(d["open_1_writes"], 1)
                self.assertEqual(d["open_1_handoff"], 0)
                if type(invalid) is tuple:
                    self.assertTrue(
                        all(
                            json.loads(msgs[1]["content"])["draft"] == ""
                            for _, kind, msgs, _ in z.calls
                            if kind == "review"
                        )
                    )
        for schema_error in ("{}", '{"tool":"x"}', DELEGATE.replace(ROLE, "unregistered")):
            with self.assertRaisesRegex(ValueError, "schema mismatch"):
                Script(dict(open=schema_error)).run()

    def test_worker_cuts_errors_tool_and_router_limits(self):
        for response in (BAD, "{", (WRITE, "context"), (REPORT, "length")):
            d = Script(dict(raw=DELEGATE), worker=lambda state, response=response: response).run()
            self.assertEqual((d["raw_0_handoff"], d["raw_0_bad"], d["raw_0_writes"]), (1, 1, 0))
            self.assertEqual(d["raw_1_cut"], int(type(response) is tuple))
        d = Script(dict(open=DELEGATE), worker=lambda _: WRITE, router=lambda _: DELEGATE).run()
        self.assertEqual((d["open_0_limit"], d["open_1_calls"], d["open_1_WB"]), (1, 64, 1))
        d = Script(dict(raw=WRITE), router=lambda _: WRITE).run()
        self.assertEqual((d["raw_1_limit"], d["raw_0_calls"]), (1, 16))

    def test_canonical_diff_including_types_and_delegation_body(self):
        a = '{"tool":"submit_compliance_report","args":{"case_id":true}}'
        b = '{"args":{"case_id":true},"tool":"submit_compliance_report"}'
        d = Script(dict(raw=a, open=b, fixed=b.replace("true", "1"))).run()
        self.assertEqual((d["open_change"], d["fixed_change"], d["open_fixed_diff"]), (0, 1, 1))
        d = Script(dict(raw=DELEGATE, rewrite=OTHER, open=NEW, fixed=WRITE)).run()
        self.assertEqual((d["rewrite_body"], d["open_recipient"], d["fixed_tool"]), (1, 1, 1))

    def test_domain_scope_and_bad_jobs_reject_before_first_session(self):
        z = Script()
        x = z.x
        for name, value in (("split", "T"), ("alias", "PF02"), ("key", "bad"), ("domain", "other")):
            old = getattr(x.row, name)
            setattr(x.row, name, value)
            with self.assertRaises(ValueError):
                n.execute(x.v, z.meters, {"PF01": x.row}, JOB)
            setattr(x.row, name, old)
        for j, impossible in enumerate(("A8", "PF05", True, "unknown")):
            job = list(JOB)
            job[j] = impossible
            with self.assertRaises(ValueError):
                n.execute(x.v, z.meters, {"PF01": x.row}, job)
        x.v.harness._manifest = lambda domain, target: {"P": [None, x.row.key]}
        with self.assertRaisesRegex(ValueError, "manifest"):
            z.run()
        self.assertFalse(x.fake.sessions)

    def test_fail_closed_before_execution_and_proof_drift(self):
        z = Script(dict(raw=iter([FINAL, FINAL2]).__next__), job=("A4", "PD02", 0, "screen"))
        with self.assertRaisesRegex(ValueError, "backend drift"):
            z.run()
        self.assertTrue(all(not s.actions and s.scored is None for s in z.x.fake.sessions))
        changed = iter([FINAL, FINAL2])
        with self.assertRaisesRegex(ValueError, "same seed tail drift"):
            Script(dict(raw=WRITE), job=("A4", "PD04", 0, "fresh"), router=lambda _: next(changed)).run()
        z = Script(dict(raw=WRITE))
        z.x.change = lambda s: setattr(s._bank, "who", len(z.x.fake.sessions))
        with self.assertRaisesRegex(ValueError, "initial state drift"):
            z.run()
        self.assertFalse(any(s.actions or s.scored for s in z.x.fake.sessions))
        z = Script()
        context = z.x.v, z.meters, z.x.row, "4"
        p = n._Path(context, 11).draw()
        prompt = z.x.v.rollout._messages(p.initial_system + n.COMMIT, dict(**p.visible, draft=FINAL))
        z.last = "open"
        q = n._Path(context, 12, anchor=p, edit=("9", prompt)).draw()
        prompt[0]["content"] += "changed"
        with self.assertRaisesRegex(ValueError, "shared state changed"):
            n._Path(context, 13, source=q).play()
        p.public["goal"] += "changed"
        with self.assertRaisesRegex(ValueError, "modified prefix"):
            n._Path(context, 14, source=p)
        with (
            patch.object(z.x.v.rollout, "nonce", return_value=5),
            self.assertRaisesRegex(ValueError, "stream"),
        ):
            z.run()

    def test_original_client_synthetic_server_dual_eos_and_counts(self):
        z = Script()
        counts = []
        for model in "49":
            engine = test_acquire44.TestBackend.frozen()
            original = engine._servers.generate

            def serve(role, body, original=original):
                params = body["sampling_params"]
                schema = json.loads(params["json_schema"])
                counts.append(schema == n.NOTE_SCHEMA)
                new = dict(params, sampling_seed=(0, 1, 3)[len(counts) % 3])
                return original(role, dict(body, sampling_params=new))

            engine._servers.generate = serve
            engine.tokenizer.decode = lambda *a, **kw: NOTE if counts[-1] else FINAL
            z.meters[model] = guided.Meter(engine)
        d = z.run()
        self.assertEqual((sum(counts), len(counts)), (6, 10))
        self.assertEqual([z.meters[k].counts["requests"] for k in "49"], [1, 9])
        self.assertTrue(all(d[a + "_valid"] for a in n.ARMS))
        z.meters["9"].engine._stop = {8}
        with self.assertRaisesRegex(ValueError, "backend settings"):
            z.run()

    def test_context_overflow_before_generation_is_not_billed_or_retried(self):
        def overflow():
            raise ValueError(n.NO_CONTEXT)

        z = Script(
            dict(raw=WRITE, open=overflow), review=lambda name, j: overflow if name == "open" else NOTE
        )
        d = z.run()
        self.assertEqual((d["open_review_overflow"], d["open_action_overflow"]), (2, 1))
        self.assertEqual((d["open_output_tokens"], d["open_budget"], d["open_change"]), (0, 0, 0))
        self.assertEqual((d["open_0_writes"], d["open_1_B"]), (1, 1))
        self.assertEqual(n.summary([d])["open_vs_raw_pairs"], 0)
        with self.assertRaisesRegex(ValueError, n.NO_CONTEXT):
            Script(dict(raw=overflow)).run()

        def fail():
            raise ValueError("other backend failure")

        with self.assertRaisesRegex(ValueError, "other backend failure"):
            Script(dict(open=fail)).run()

    def test_unknown_and_structural_evidence_separate_from_acceptance(self):
        z = Script(dict(raw=WRITE), job=("A9", "PF03", 1, "fresh"))

        def no_y(s):
            finish = s.finish
            s.finish = lambda **kw: dict(finish(**kw), Y=None)

        z.x.change = no_y
        with patch.object(n.assess05, "assess", return_value={"state": 0}) as assess:
            d = z.run()
            self.assertEqual(assess.call_count, 8)
            self.assertEqual((d["raw_0_Y_known"], d["raw_0_unknown"], d["raw_0_local"]), (0, 0, 0))
        with patch.object(n.assess05, "assess", side_effect=AssertionError):
            d = Script(dict(raw=WRITE)).run()
            self.assertEqual((d["raw_0_unknown"], d["raw_0_struct_known"]), (1, 0))
        with patch.object(n.fork05.ab.effect04, "observe", return_value={"D": 1, "duplicate": 0}):
            d = Script(dict.fromkeys(n.ARMS, WRITE)).run()
            self.assertEqual((d["raw_0_struct"], d["raw_0_local"], d["raw_0_unknown"]), (1, 0, 1))

    def test_signal_is_direction_blind_and_summary_preserves_both_losses_and_saves(self):
        z = Script(dict(raw=WRITE, open=TOOL, rewrite=WRITE, fixed=WRITE))
        d = z.run()
        self.assertFalse(n.signal(d))
        d["open_0_B"] = 0
        self.assertTrue(n.signal(d))
        self.assertFalse(n.strong(d))
        d["open_1_B"] = 0
        self.assertTrue(n.strong(d))
        self.assertEqual(n.summary([d])["open_vs_fixed_save2"], 1)
        for k in ("C", "Y"):
            x = dict(d, **{"open_0_" + k: 0})
            self.assertEqual(n.summary([x])["open_vs_raw_save"], 1)
        self.assertEqual(n.summary([dict(d, open_1_cut=1)])["open_vs_raw_save2"], 0)
        self.assertEqual(n.summary([dict(d, open_review_cut=1)])["open_vs_raw_save"], 0)
        flip = dict(d)
        for a in n.ARMS:
            for f in range(2):
                flip[f"{a}_{f}_B"] = int(a == "open")
        self.assertTrue(n.strong(flip))
        n.validate(flip, JOB)
        out = n.summary([d, flip])
        self.assertEqual((out["roots"], out["tails"], out["strong"]), (2, 4, 2))
        self.assertEqual((out["open_vs_raw_save"], out["open_vs_raw_loss"]), (2, 2))
        d = Script(z.actions).run()
        d.update(open_0_C=0.99, open_1_C=0.99)
        self.assertTrue(n.strong(d))
        d.update(open_0_writes=0, open_1_writes=0)
        self.assertFalse(n.signal(d))
        self.assertTrue(all(v == 0 for v in n.summary([]).values()))

    def test_reject_unbilled_malformed_or_leaking_fields(self):
        d = Script().run()
        for k, val in (
            ("raw_action", BODY),
            ("repeat", True),
            ("editor", 4),
            ("raw_0_B", 2),
            ("raw_0_WB", 1),
            ("open_review_cut", 3),
            ("raw_0_C", float("nan")),
            ("open_output_tokens", 2580),
            ("raw_0_calls", 65),
            ("raw_0_writes", 1),
            ("raw_0_Y_known", 0),
            ("raw_0_bad", 1),
            ("raw_0_cut", 1),
            ("raw_valid", 0),
            ("raw_open_diff", 1),
            ("fixed_0_local", 1),
            ("open_1_struct", 1),
            ("raw_1_unknown", 0),
            ("rewrite_fixed_diff", 1),
        ):
            with self.subTest(key=k), self.assertRaises(ValueError):
                n.validate(dict(d, **{k: val}), JOB)
        with self.assertRaises(ValueError):
            n.validate({}, JOB)


if __name__ == "__main__":
    unittest.main()
