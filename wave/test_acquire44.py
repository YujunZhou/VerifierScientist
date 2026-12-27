"""仅合成 CPU。禁用真实模型、题库、标签与服务。"""

import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from types import SimpleNamespace

import ab
import acquire44 as ac
import guided
import pairs05
import prefix_probe as pp
import science05
from test_ab import (
    BODY,
    DELEGATE,
    FINAL,
    RECEIPT,
    REPO,
    REPORT,
    ROLE,
    SECRET,
    WRITE,
    Fixture,
)

OTHER = DELEGATE.replace(BODY, BODY + "2")


def scripted(first=(DELEGATE, OTHER), worker=(WRITE, REPORT), router=FINAL):
    choices = iter(first)

    def answer(kind, data):
        if kind == "worker":
            return worker[min(len(worker) - 1, len(data["history"]))]
        return router if data["history"] else next(choices)

    return Fixture(answer)


def collect(x, side="F9", mode="enum", wave=0, i=0):
    x.v.join_key = bytes(32)
    counts = pp.usage()

    def script(engine):
        def call(messages, **opts):
            if len(x.calls) < 2:
                assert all(not s.actions and s.scored is None for s in x.fake.sessions)
            ans = engine.generate(messages, **opts)
            # 脚本默认每次给两个假 token。截断时补齐对应的长度边界。
            if ans["finish_reason"] == "length":
                ans["generated_ids"] = range(opts["max_new_tokens"])
            if ans["finish_reason"] == "context":
                ans["prompt_ids"] = range(32766)
            pp.count_tokens(counts, ans)
            return ans

        return ac.Synthetic(SimpleNamespace(generate=call))

    try:
        d, v, xtra = ac.acquire(
            x.v, {s: script(m) for s, m in x.engines.items()}, x.row, i, side, mode, wave
        )
    finally:
        assert all(s.closed for s in x.fake.sessions)
    raw = json.dumps((d, xtra), sort_keys=True)
    assert all(k not in raw for k in (BODY, ROLE, SECRET, RECEIPT, x.row.key, "synthetic-"))
    assert all(k not in json.dumps(v) for k in (SECRET, RECEIPT))
    cost = ac.validate(*json.loads(raw), x.row, i, side, mode, wave)
    assert cost == pairs05.validate(d, x.row, ac.index(i, wave), side)
    assert pp.totals(cost.values()) == counts
    assert all(cost[s]["requests"] == sum(a == s for a, *_ in x.calls) for s in "49")
    return d, v, xtra


class TestAcquisition(unittest.TestCase):
    def test_seeds_modes_replay_and_prompt_boundaries(self):
        common = None
        for mode in ac.MODES:
            for side in ("F4", "F9"):
                x = scripted()
                d, v, extra = collect(x, side, mode)
                self.assertEqual(d["eligible"], 1)
                self.assertEqual(v["actions"], [DELEGATE, OTHER])
                self.assertEqual(extra["first_worker_B"], [[1, 1], [1, 1]])
                self.assertEqual(extra["pre_B"], [[0, 0], [0, 0]])
                self.assertEqual(len(x.calls), 14)
                self.assertEqual(sum(s.scored is True for s in x.fake.sessions), 4)
                records = extra["calls"]
                self.assertEqual(len(records), 18)
                self.assertEqual(sum(c["stage"] == "replay" for c in records), 4)
                real = [c for c in records if not c["reused"]]
                self.assertEqual(len(real), len(x.calls))
                found = []
                for (size, kind, messages, opts), c in zip(x.calls, real):
                    system = messages[0]["content"]
                    found.append(opts["seed"])
                    self.assertEqual(size, c["size"])
                    if kind == "worker":
                        self.assertEqual(size, "4")
                        self.assertEqual(system, x.v.rollout.WORKER + "\n")
                        self.assertNotIn("json_schema", opts)
                    else:
                        self.assertEqual(size, side[1])
                        base = (
                            x.v.rollout.HUB + "\n\n" + ab.ROSTER + x.v.rollout.dump([ROLE, pp.NEW])
                        )
                        before = not json.loads(messages[1]["content"])["history"]
                        guide = mode in ("scope", "guide") or mode == (
                            "early" if before else "late"
                        )
                        self.assertEqual(system, base + ("\n" + ac.SCOPE if guide else ""))
                        self.assertEqual(c["guided"], int(guide))
                        schema = (
                            None if mode in ("list", "guide") else ab.schema([ROLE, pp.NEW], True)
                        )
                        self.assertEqual(opts.get("json_schema"), schema)
                if common is None:
                    common = found
                self.assertEqual(found, common)
                self.assertEqual(found[2:5], found[5:8])
                self.assertEqual(found[8:11], found[11:14])
                self.assertEqual(len(set(found)), 8)
        for wave, i in ((1, 0), (0, 1), (0, 2)):
            x = scripted()
            collect(x, wave=wave, i=i)
            self.assertFalse(set(common) & {opts["seed"] for *_, opts in x.calls})

    def test_duplicate_canonical_action_reuses_two_tails(self):
        x = scripted((WRITE, '{ "args": {}, "tool":"write" }'))
        d, v, e = collect(x, mode="list")
        self.assertFalse(d["different"])
        self.assertEqual(len(x.calls), 4)
        self.assertEqual(v["traces"][0], v["traces"][1])
        self.assertEqual(e["pre_B"], [[1, 1], [1, 1]])
        self.assertEqual(sum(c["reused"] for c in e["calls"]), 6)
        self.assertTrue(
            all(
                not c["executed"] and c["source"] == 0 and c["reused"]
                for c in e["calls"]
                if c["candidate"] and c["flow"] >= 0
            )
        )
        e["calls"][-1]["executed"] = 1
        with self.assertRaises(ValueError):
            ac.validate(d, e, x.row, 0, "F9", "list", 0)

    def test_cut_actions_never_execute_despite_complete_json(self):
        deep = scripted((("[" * 1100, "length"), FINAL))
        d, _, e = collect(deep)
        self.assertEqual((d["eligible"], e["calls"][0]["conforms"]), (0, 0))
        self.assertEqual(e["cut"], [[1, 1], [0, 0]])
        x = scripted(((WRITE, "length"), WRITE))
        d, view, e = collect(x)
        self.assertEqual((d["eligible"], d["different"]), (0, 1))
        self.assertEqual(e["cut"], [[1, 1], [0, 0]])
        self.assertEqual(view["traces"][0], [])
        self.assertEqual(view["actions"][0], "")
        self.assertTrue(
            all(
                not c["executed"] and not c["valid"] and c["conforms"]
                for c in e["calls"]
                if c["truncated"]
            )
        )
        self.assertEqual([m["calls"] for m in d["outcomes"][0]], [0, 0])
        self.assertEqual([m["calls"] for m in d["outcomes"][1]], [1, 1])
        x = scripted(worker=((WRITE, "context"),), router=(WRITE, "length"))
        d, _, e = collect(x)
        self.assertEqual(d["eligible"], 1)
        self.assertEqual(e["cut"], [[1, 1], [1, 1]])
        self.assertEqual(len(x.calls), 10)
        self.assertTrue(all(not m["calls"] and m["bad"] == 2 for a in d["outcomes"] for m in a))
        for c in e["calls"]:
            if c["stage"] == "tail":
                self.assertEqual(c["budget"], 2 if c["role"] == "worker" else 2048)
                self.assertEqual(c["finish"], "context" if c["role"] == "worker" else "length")
                self.assertEqual(c["executed"], 0)

    def test_uncut_enum_matches_frozen_pairs(self):
        for heads in [(DELEGATE, OTHER), (DELEGATE, DELEGATE), (FINAL, WRITE)]:
            for side in ("F4", "F9"):
                f = scripted(heads)
                f.v.join_key = bytes(32)
                old = pairs05.acquire(f.v, f.engines, f.row, ac.index(2, 1), side)
                x = scripted(heads)
                d, v, _ = collect(x, side, "enum", wave=1, i=2)
                self.assertEqual((d, v), old)
                self.assertEqual(x.calls, f.calls)

    def test_constrained_protocol_fault_stops_but_bad_action_is_measurement(self):
        for stage, x in (
            ("draw", scripted(("{}", FINAL))),
            ("tail", scripted(router=DELEGATE.replace(ROLE, SECRET))),
        ):
            with self.assertRaisesRegex(ValueError, "schema mismatch") as caught:
                collect(x, mode="early")
            safe = caught.exception.safe44
            self.assertEqual((safe["stage"], safe["category"]), (stage, "action_schema"))
            self.assertEqual(
                set(safe), {"stage", "size", "input", "output", "budget", "backend", "category"}
            )
            self.assertNotIn(SECRET, json.dumps(safe))
        x = scripted((DELEGATE.replace(ROLE, "unknown"), FINAL))
        d, _, e = collect(x, mode="guide")
        self.assertFalse(e["calls"][0]["conforms"])
        self.assertEqual(d["first"][0]["bad_kind"], "unknown_recipient")
        x = scripted((DELEGATE.replace(BODY, " "), WRITE.replace("write", "unknown")))
        d, _, e = collect(x)
        self.assertEqual([h["bad_kind"] for h in d["first"]], ["missing_task", "invalid_tool"])
        self.assertTrue(all(c["conforms"] and not c["executed"] for c in e["calls"]))

    def test_provenance_and_tamper_rejection(self):
        x = scripted()
        for opts in ({"i": True}, {"wave": -1}, {"mode": "none"}, {"side": "F8"}):
            with self.assertRaises(ValueError):
                collect(x, **opts)
        row = x.row
        for k, v in (("split", "T"), ("domain", "outside"), ("key", "missing")):
            old = getattr(row, k)
            setattr(row, k, v)
            with self.assertRaises(ValueError):
                collect(x)
            setattr(row, k, old)
        self.assertEqual(x.calls, [])
        d, _, e = collect(x)
        for path, value in (
            (("calls", 1, "generated_tokens"), 3),
            (("calls", 2, "reused"), 0),
            (("calls", 0, "turn"), 2),
            (("calls", 0, "executed"), 1),
            (("calls", 5, "stage"), "draw"),
            (("calls", 3, "phase"), "prefix"),
            (("calls", 4, "candidate"), 1),
            (("calls", 4, "flow"), 1),
            (("calls", 5, "backend"), "length"),
            (("calls", 5, "budget"), 5),
            (("calls", 5, "truncated"), 1),
            (("calls", 5, "guided"), 1),
            (("calls", 5, "model_output"), "not allowed"),
            (("calls", 5, "size"), "4"),
            (("semantic", 0, 1), 1),
            (("cut", 1, 0), 1),
            (("pre_B", 0, 0), 1),
            (("item", 0, 0), 1),
            (("pre_WB", 0, 0), 1),
        ):
            with self.subTest(path=path):
                edited = deepcopy(e)
                edited[path[0]][path[1]][path[2]] = value
                with self.assertRaises(ValueError):
                    ac.validate(d, edited, row, 0, "F9", "enum", 0)

    def test_limit_and_first_delegation_after_router_tool(self):
        def answer(kind, data):
            if kind == "worker":
                return WRITE
            return DELEGATE if data["history"] else WRITE

        for mode in ("early", "late"):
            x = Fixture(answer)
            d, _, e = collect(x, mode=mode)
            self.assertTrue(all(m["limit"] and m["calls"] == 64 for a in d["outcomes"] for m in a))
            for c in e["calls"]:
                guided_here = c["phase"] == ("prefix" if mode == "early" else "router")
                self.assertEqual(c["guided"], int(guided_here))
            self.assertEqual(e["pre_B"], e["first_worker_B"])


class TestJudges(unittest.TestCase):
    def setUp(self):
        row = Fixture().row
        self.views = [ac.simulate_acquire(row, i, "F4", "enum", 3)[1] for i in range(3)]
        self.views[-1].pop("traces")

    def test_static_and_review_meter(self):
        judge = ac.Judge(science05._Simulation(), "9")
        base = science05.fixed(judge, self.views[-1], 4)
        first = science05.run(judge, self.views, 2, baseline=base, target_i=4)
        self.assertEqual(science05.validate(first), ac.validate_judge(judge.calls, "9"))
        self.assertEqual({c["stage"] for c in judge.calls}, {"draft", "review", "score"})
        self.assertTrue(all(c["valid"] for c in judge.calls))
        altered = deepcopy(judge.calls)
        altered[0]["reused"] = 1
        with self.assertRaises(ValueError):
            ac.validate_judge(altered, "9")

    def test_parseable_truncated_scores_abstain(self):
        class Cut(science05._Simulation):
            def generate(self, messages, **opts):
                ans = super().generate(messages, **opts)
                ans.update(finish_reason="length", generated_ids=range(opts["max_new_tokens"]))
                return ans

        judge = ac.Judge(Cut(), "4")
        result = science05.run(judge, self.views, 4)
        self.assertTrue(all(p is None for p in result["picks"].values()))
        self.assertEqual(result["rules"]["Open"]["status"], "invalid")
        self.assertEqual(len(judge.calls), 5)
        self.assertTrue(
            all(c["truncated"] and c["conforms"] and not c["valid"] for c in judge.calls)
        )
        self.assertEqual(ac.validate_judge(judge.calls, "4"), science05.validate(result))

    def test_forced_score_shape(self):
        class Bad(science05._Simulation):
            def generate(self, messages, **opts):
                ans = super().generate(messages, **opts)
                ans["text"] = '{"scores":[5,1]}'
                return ans

        with self.assertRaisesRegex(ValueError, "schema mismatch") as caught:
            science05.fixed(ac.Judge(Bad(), "4"), self.views[-1], 1)
        self.assertEqual(caught.exception.safe44["category"], "score_schema")


class TestBackend(unittest.TestCase):
    """原版 Engine.generate 与 guided.Meter，仅替换模板、解码和本地服务返回值。"""

    @staticmethod
    def frozen():
        cls = pp.modules(REPO, files=("vs/servers.py", "vs/model.py")).model.Engine
        engine = cls.__new__(cls)
        engine._lock = threading.Lock()
        engine._vocab, engine._stop = 32, {8, 9}
        engine._paths = {"base": "synthetic"}
        engine.poll = lambda: None

        def prepare(messages, **kw):
            data = json.loads(messages[-1]["content"])
            if data.get("history"):
                return range(32768)
            return [1] * data.get("n", 3)

        def serve(role, body):
            p = body["sampling_params"]
            assert p["stop_token_ids"] == [8, 9] and p["no_stop_trim"]
            code = p["sampling_seed"] % 4
            terminal = [8, 9, 1, 9][code]
            ids = [1] * (p["max_new_tokens"] - 1 if code >= 2 else 1) + [terminal]
            end = {"type": "length"} if code >= 2 else {"type": "stop", "matched": terminal}
            meta = {
                "finish_reason": end,
                "prompt_tokens": len(body["input_ids"]),
                "output_token_logprobs": [(0.0, t, "") for t in ids],
            }
            return {"output_ids": ids, "meta_info": meta}

        engine.tokenizer = SimpleNamespace(
            eos_token_id=8, apply_chat_template=prepare, decode=lambda *a, **kw: FINAL
        )
        engine._servers = SimpleNamespace(generate=serve)
        return engine

    def test_lanes_and_window(self):
        engine = self.frozen()
        old = engine._servers

        def one(i):
            meter = guided.Meter(engine)
            payload = {
                "history": [1, 2],
                "request": "synthetic",
                "tools": [],
                "n": 32765 if i > 7 else 3,
            }
            messages = [
                {"role": "system", "content": ""},
                {"role": "user", "content": json.dumps(payload)},
            ]
            opts = {"seed": i, "max_new_tokens": 2048, "mode": "base"}
            if i % 8 >= 4:
                opts.update(json_schema=ab.schema([ROLE], True))
            reply, info = ac._generate(meter, messages, opts)
            self.assertEqual(info["removed"], 2)
            self.assertEqual(
                info["last"], ("tokenizer", "other_stop", "nonstop", "other_stop")[i % 4]
            )
            self.assertEqual(info["matched"], int(i % 4 < 2))
            self.assertEqual(info["backend"], "stop" if i % 4 < 2 else "length")
            self.assertEqual(info["budget"], 3 if i > 7 else 2048)
            self.assertEqual(info["truncated"], int(i % 4 == 2))
            expected = "context" if i > 7 else "length"
            self.assertEqual(reply["finish_reason"], expected if i % 4 == 2 else "eos")
            self.assertEqual(meter.counts["requests"], 1)
            for k in ("prompt_tokens", "generated_tokens"):
                self.assertEqual(meter.counts[k], info[k])
            self.assertIs(meter.engine, engine)
            self.assertIs(engine._servers, old)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(one, range(32)))
        self.assertIs(engine._servers, old)
        engine._stop = {8}
        with self.assertRaisesRegex(ValueError, "wave backend settings"):
            one(0)


if __name__ == "__main__":
    unittest.main()
