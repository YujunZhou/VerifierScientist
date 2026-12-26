import json
import unittest
from unittest.mock import patch
import ab
import test_run04
import probe


class Diagnostics(unittest.TestCase):
    def test_categories(self):
        schema = ab.schema(["agent"], True)
        for text, kind in [
            ('{"final":"ok"}', "ok"),
            ("[]", "not_object"),
            ('{"final":1}', "type"),
            ('{"delegate":"x","task":"ok"}', "enum"),
            ('{"tool":"x","args":{},"final":"ok"}', "keys"),
            ('{"final":"x', "unclosed"),
            ('{"final":"a\nb"}', "control"),
            ('{"final":"a"}x', "trailing"),
        ]:
            self.assertEqual(probe.classify(text, schema), kind)

    def test_probe_tap(self):
        e = test_run04.Stub("4")
        e.tokenizer.decode = lambda *args, **kwargs: '{"final":"PRIVATEX'
        e.tokenizer.eos_token_id = 11
        e._stop = {10, 11}
        e._servers.generate = lambda *a: dict(
            meta_info=dict(prompt_tokens=2, finish_reason=dict(type="stop", matched=11)), output_ids=[2, 11]
        )
        m = probe.Watch(e, "4")
        with patch.object(probe, "replay_mask", return_value="open_allowed"):
            out = m.generate(
                [],
                seed=11,
                mode="base",
                temperature=0.7,
                max_new_tokens=64,
                json_schema=ab.schema(["agent"], True),
            )
        self.assertEqual(m.counts["requests"], 1)
        self.assertNotIn("PRIVATEX", json.dumps(m.hit))
        self.assertFalse(ab._conforms(out["text"], ["agent"], True))
        for k, v in dict(cause="unclosed", last="tokenizer", matched=True, finish="stop", n=2).items():
            self.assertEqual(m.hit[k], v)

    def test_strict_witness(self):
        case = dict(
            status="mismatch",
            cause="unclosed",
            finish="stop",
            matched=True,
            last="other_stop",
            masks=dict(tokenizer="open_allowed", union="open_blocked"),
        )
        self.assertTrue(probe.evidence(case))
        for key, value in (
            ("cause", "keys"),
            ("matched", False),
            ("finish", "length"),
            ("last", "nonstop"),
            ("masks", {}),
        ):
            self.assertFalse(probe.evidence({**case, key: value}))

    def test_both_stops_required(self):
        from types import SimpleNamespace as NS

        for stops in ({10}, {10, 11, 12}):
            with self.assertRaisesRegex(ValueError, "stop set"):
                probe.preflight(NS(tokenizer=NS(eos_token_id=10), _stop=stops))
        ok = [["ok", "stop", True]]
        self.assertTrue(probe.passed(dict(tokenizer=ok, other_stop=ok)))
        self.assertFalse(probe.passed(dict(tokenizer=ok)))
        for test in (["ok", "stop", False], ["ok", "length", True], ["unclosed", "stop", True]):
            self.assertFalse(probe.passed(dict(tokenizer=ok, other_stop=[test])))

    def test_schedule(self):
        names = [s + "_" + str(j) for s, n in probe.source.FAILED.items() for j in range(n)]
        ranked = probe.order(names)
        self.assertEqual(sorted(ranked), sorted(names))
        self.assertEqual({n[:2] for n in ranked[:8]}, set(probe.source.FAILED))
        self.assertEqual(probe.order(list(reversed(names))), ranked)


class Flow(unittest.TestCase):
    def run_case(self, mode):
        import contextlib
        from types import SimpleNamespace as NS
        import guided
        import prefix_probe as pp
        import run04
        import study

        e = test_run04.Stub
        calls = []
        old = guided.server_flags

        @contextlib.contextmanager
        def engines(*a):
            fixed = guided.server_flags is not old
            out = {}
            for size in "49":
                obj = e(size)
                obj._paths = {"base": "/model" + size}
                obj._stop = {10, 11}
                obj.tokenizer.eos_token_id = 11
                obj.tokenizer.decode = lambda ids, **kw: (
                    '{"final":"done"}' if fixed or mode == "none" else '{"final":"X'
                )

                def serve(role, body):
                    self.assertNotIn("logit_bias", body["sampling_params"])
                    return dict(
                        meta_info=dict(prompt_tokens=2, finish_reason=dict(type="stop", matched=11)),
                        output_ids=[2, 11],
                    )

                obj._servers.generate = serve
                out[size] = obj
                args = guided.server_flags(["--skip-tokenizer-init", "--model-path", "/model" + size])
                if fixed:
                    self.assertEqual(
                        json.loads(args[args.index("--json-model-override-args") + 1]),
                        dict(eos_token_id=[10, 11]),
                    )
            yield out

        names = probe.order([s + "_" + str(j) for s, n in probe.source.FAILED.items() for j in range(n)])
        jobs = {k: (k[:2], k, 40) for k in names}
        a = NS(
            plan=dict(versions={}, model_root="/mock", models={}),
            v=NS(),
            rows={},
            jobs=jobs,
            failures=names,
        )

        def execute(v, meters, rows, job):
            calls.append(job[1])
            if mode == "error":
                raise RuntimeError("do not return")
            result = meters["4"].generate(
                [dict(role="user", content="do not return")],
                json_schema=ab.schema(["agent"], True),
                seed=11,
                mode="base",
            )
            if not ab._conforms(result["text"], ["agent"], True):
                raise ValueError("G04 schema mismatch")
            return {}

        a.plan["batch"] = "a" * 24
        records = []
        with (
            patch.dict(probe.os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7", "MODELS": "/mock"}),
            patch.object(run04, "versions", return_value={}),
            patch.object(run04.src, "project"),
            patch.object(study, "execute", execute),
            patch.object(study, "check_block"),
            patch.object(guided, "engines", engines),
            patch.object(guided, "canary", return_value=pp.usage()),
            patch.object(probe, "stress", return_value={"tokenizer": [["ok", "stop", True]]}),
            patch.object(probe, "preflight", return_value=2),
            patch.object(
                probe, "replay_mask", return_value={"union": "open_blocked", "other": "open_allowed"}
            ),
        ):
            result = probe.diagnose(a, records.append)
        self.assertIs(guided.server_flags, old)
        self.assertNotIn("do not return", json.dumps(records))
        self.assertEqual(sorted(calls), sorted(names[: len(calls)]))
        return result

    def test_paired(self):
        r = self.run_case("hit")
        self.assertEqual((r["attempted"], r["witnesses"], r["paired_valid"]), (8, 8, 8))

    def test_no_repro(self):
        r = self.run_case("none")
        self.assertEqual((r["attempted"], r["witnesses"]), (16, 0))
        self.assertNotIn("paired_valid", r)

    def test_other_error(self):
        r = self.run_case("error")
        self.assertEqual((r["attempted"], r["witnesses"], r["other_errors"]), (8, 0, 8))
        self.assertNotIn("paired_valid", r)
