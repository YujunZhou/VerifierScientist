"""Network-free serving and request path from real environments to Router tokens."""

import asyncio
from collections import Counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from g11.test_panel import Script
from . import manager, serving, plan, report


class Codec:
    pad_token_id = 0
    chat_template = "test"
    special_tokens_map = {}
    backend_tokenizer = SimpleNamespace(to_str=lambda: "fixture")

    def __init__(self):
        self.table = []

    def apply_chat_template(self, messages, **opts):
        self.table.append(messages)
        return [len(self.table) - 1]

    def decode(self, ids, **opts):
        return Script().generate(self.table[ids[0]], seed=0)["text"]


class Pool:
    def __init__(self):
        self.calls = Counter()

    def check(self):
        pass

    def generate(self, role, payload):
        self.calls[role] += 1
        y = payload["input_ids"] + [248046]
        return dict(
            output_ids=y,
            meta_info=dict(
                prompt_tokens=1,
                finish_reason={"type": "stop"},
                output_token_logprobs=[(-1.0, t, None) for t in y],
            ),
        )


class Pipeline(TestCase):
    def test_roles_and_streams(self):
        codec = Codec()
        fp = dict(
            vocab=250000,
            family="qwen3_5",
            tokenizer=serving.m._hash_json(["fixture", "test", {}, [248044, 248046]]),
        )
        pool = Pool()
        with patch.object(serving.m, "_tokenizer", return_value=codec):
            worker = serving.client("fixture", fp, pool)
            actor = serving.client("fixture", fp, pool, "policy")
        actor.generate([dict(content=""), dict(content='{"request":"task","history":[1]}')], seed=1)
        self.assertEqual(pool.calls, {"policy": 1})
        plan.p.setup()
        keys = [plan.partition(s, 0, 1)[0] for s in plan.p.SOURCES]
        slots = (keys * 2)[: plan.BATCH]
        actor_calls = []

        async def generate(**kw):
            params = kw["sampling_params"]
            actor_calls.append(params["sampling_seed"])
            return SimpleNamespace(token_ids=kw["prompt_ids"] + [248044], stop_reason="stop")

        info = dict(size="4", schedule=slots, hints={})
        mgr = manager.Manager(info, SimpleNamespace(generate=generate), worker, None)
        rolls = asyncio.run(mgr.collect(0))
        rows = manager.flatten(rolls)
        self.assertEqual(len(rolls), 48)
        self.assertEqual(len(rows), len(actor_calls))
        self.assertTrue(all(t["action"][-1] == 248044 for t in rows))
        self.assertEqual(sum(r["cost"]["calls"] for r in rolls), len(rows) + pool.calls["base"])
        self.assertGreater(pool.calls["base"], 0)
        self.assertEqual(len(set(actor_calls)), len(rows))
        self.assertEqual(len(set(r["uid"] for r in rolls)), plan.BATCH)

    def test_scoped_plan(self):
        env = {"G13_SIZES": "9", "G13_METHODS": "contrast"}
        brief = plan.preview(env)
        self.assertEqual((brief["jobs"], brief["max_trains"], brief["ready"]), (12, 8, 2))
        self.assertEqual(brief["methods"], ["base", "grpo", "contrast"])
        meta = dict(scope=plan.scope(env), version="a" * 16, batch="b" * 32, n=1)
        jobs = plan.selected(meta)
        self.assertTrue(all(j["size"] == "9" for j in jobs))
        self.assertIn("done=0/12", report.render(meta, jobs, {}, "running"))
        with self.assertRaises(ValueError):
            report.render(meta, plan.jobs(), {}, "running")
        for bad in ({"G13_SIZES": "35"}, {"G13_METHODS": "contrast,contrast"}, {"G13_METHODS": ""}):
            with self.assertRaises(ValueError):
                plan.scope(bad)
        self.assertEqual(plan.preview({})["main_positions"], 62400)
