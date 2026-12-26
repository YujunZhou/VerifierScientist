"""CPU-only tests. All requests and responses here are synthetic."""

import copy
import json
import re
import unittest

import selector

import judge04 as c


class Engine:
    def __init__(self, respond=lambda data, system: '{"keep":true}', reason="eos"):
        self.respond, self.reason = respond, reason
        self.calls = []

    def generate(self, messages, **options):
        self.calls.append((messages, options))
        data, system = json.loads(messages[1]["content"]), messages[0]["content"]
        raw = self.respond(data, system)
        return dict(text=raw, finish_reason=self.reason, prompt_ids=[7, 8], generated_ids=[3])


def constant_scores(data, system):
    if "scores" in system:
        return json.dumps({"scores": [1] * len(data["candidates"])})
    return '{"keep":true}'


class Scoring(unittest.TestCase):
    def test_inventory(self):
        c.self_check()
        self.assertEqual(len(c.jobs()), 32)
        self.assertEqual(c.jobs(), sorted(set(c.jobs()), key=c.jobs().index))
        self.assertEqual(len([j for j in c.jobs() if j.startswith("r")]), 8)
        with self.assertRaises(ValueError):
            c.run(Engine(), "s99")
        for n in range(2, 6):
            schema = c.score_schema(n)
            self.assertFalse(schema["additionalProperties"])
            self.assertEqual(schema["required"], ["scores"])
            sizes = schema["properties"]["scores"]["anyOf"]
            self.assertEqual({x["maxItems"] for x in sizes}, {0, n})
            full = next(x for x in sizes if x["maxItems"])
            self.assertEqual(full["minItems"], n)
            for branch in sizes:
                self.assertIs(branch["items"], False)
                self.assertEqual(
                    branch.get("prefixItems", []),
                    [{"type": "integer", "enum": [0, 1, 2, 3, 4]}] * branch["maxItems"],
                )
        for n in (True, 1, 6, 4.0):
            with self.assertRaises(ValueError):
                c.score_schema(n)

    def test_identical_prompts_and_reverse(self):
        engine = Engine(constant_scores)
        for job in (j for j in c.jobs() if j.startswith("s")):
            out = c.run(engine, job)
            usage = c.validate(job, json.loads(json.dumps(out)))
            self.assertEqual(usage, {"requests": 4, "prompt_tokens": 8, "generated_tokens": 4})
            self.assertEqual(len(engine.calls), 4)
            f, r, gf, gr = engine.calls
            for raw, forced in ((f, gf), (r, gr)):
                args = forced[1].copy()
                data = json.loads(raw[0][1]["content"])
                self.assertEqual(args.pop("json_schema"), c.score_schema(len(data["candidates"])))
                self.assertEqual(raw, (forced[0], args))
                self.assertEqual(args["max_new_tokens"], 96)
                self.assertEqual(args["temperature"], 0.0)
                self.assertEqual(data["checks"], [selector.BASE])
                self.assertEqual(raw[0][0]["content"], selector.GUARD + selector.SCORE)
            fwd = json.loads(f[0][1]["content"])
            fwd["candidates"].reverse()
            self.assertEqual(fwd, json.loads(r[0][1]["content"]))
            self.assertEqual(f[1], r[1])
            engine.calls.clear()

    def test_recompute_targets_from_prompts_only(self):
        def solve(data, system):
            goal = data["goal"]
            if "unavailable" in goal:
                return '{"scores":[]}'
            rows = goal.split(": ")[-1].rstrip(".").split(", ")
            table = dict(row.split(" ") for row in rows)
            codes = [re.search(r"[A-Z][0-9]", text).group() for text in data["candidates"]]
            if "lowest total" in goal:
                costs = [sum(map(int, table[key].split("+"))) for key in codes]
                points = [int(cost == min(costs)) for cost in costs]
            else:
                target = set(goal.split("providing both ")[1].split(".")[0].split(" and "))
                points = [int(set(table[key].split("+")) == target) for key in codes]
            return json.dumps(dict(scores=points))

        for job in (j for j in c.jobs() if j.startswith("s")):
            res = c.run(Engine(solve), job)
            for pair in res["scores"].values():
                self.assertTrue(c._decision(pair, c._case(job).gold).correct, job)

    def test_faults(self):
        cases = [
            ("bad", "json"),
            ('{"scores":[],"scores":[]}', "key"),
            ("{}", "key"),
            ('{"extra":1,"scores":[]}', "key"),
            ("[]", "type"),
            ('{"scores":["1",2]}', "type"),
            ('{"scores":[true,2]}', "type"),
            ('{"scores":[1,2.0]}', "type"),
            ('{"scores":{}}', "type"),
            ('{"scores":[1]}', "length"),
            ('{"scores":[0,5]}', "range"),
            ('{"scores":[-1,1]}', "range"),
            ('{"scores":[]}', "ok"),
            ('</think>\n```json\n{"scores":[0,4]}\n```', "ok"),
        ]
        for raw, error in cases:
            with self.subTest(raw=raw):
                res = c.run(Engine(lambda *_: raw, "length"), "s2_0_u")
                c.validate("s2_0_u", res)
                req = res["scores"]["raw"][0]
                self.assertEqual(req["error"], error)
                self.assertEqual(req["finish"], "length")
                self.assertEqual(req["scores"] is None, error != "ok")

    def test_decisions(self):
        for f, r, gold, reason, correct in [
            ([2, 1], [0, 3], (0,), "selected", True),
            ([2, 1], [0, 3], (1,), "selected", False),
            ([2, 1], [2, 1], (0,), "unstable", False),
            ([4, 4, 1], [0, 3, 3], (0, 1), "tie", True),
            ([0, 0, 0], [1, 1, 1], (0, 1), "tie", False),
            ([4, 4, 1], [3, 3, 0], (0, 1), "unstable", False),
            ([], [], None, "abstain", True),
            ([], [], (1,), "abstain", False),
            ([], [2, 1], None, "partial", False),
            ([1, 1], [2, 2], None, "tie", False),
            (None, [], None, "invalid", False),
            ([], None, None, "invalid", False),
        ]:
            with self.subTest(f=f, r=r):
                val = c._decision([dict(scores=f), dict(scores=r)], gold)
                self.assertEqual((val.reason, val.correct), (reason, correct))

    def test_invalid_storage(self):
        job = "s2_0_u"
        out = c.run(Engine(constant_scores), job)
        for patch in (
            dict(scores=[True, 1]),
            dict(scores=[1]),
            dict(scores=[1, 9]),
            dict(error="key"),
            dict(finish="UNKNOWN"),
            dict(error="cite"),
            dict(text="secret"),
            dict(generated_tokens=97),
            dict(prompt_tokens=0),
            dict(prompt_tokens=32768),
        ):
            changed = copy.deepcopy(out)
            changed["scores"]["raw"][0].update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                c.validate(job, changed)
        with self.assertRaises(ValueError):
            c.validate("s2_1_u", out)
        with self.assertRaises(ValueError):
            c.validate(job, {**out, "raw": "secret"})
        with self.assertRaises(ValueError):
            c.report({job: out})

    def test_engine_failures_propagate(self):
        def boom(*_):
            raise RuntimeError("transport")

        with self.assertRaises(RuntimeError):
            c.run(Engine(boom), "s2_0_u")


class Reviews(unittest.TestCase):
    def test_keep_reuses_and_same_prior(self):
        engine = Engine(constant_scores)
        out = c.run(engine, "r0")
        usage = c.validate("r0", out)
        self.assertEqual(usage, {"requests": 16, "prompt_tokens": 32, "generated_tokens": 16})
        self.assertEqual(set(out["scores"]), {"draft", "five", "base"})
        self.assertEqual(len(engine.calls), 16)
        reviews = []
        probes = []
        for messages, args in engine.calls:
            data = json.loads(messages[1]["content"])
            if "traces" in data:
                reviews.append(data)
                self.assertEqual(args["max_new_tokens"], 256)
                self.assertNotIn("json_schema", args)
            else:
                probes.append(data)
                self.assertEqual(args["json_schema"], c.score_schema(2))
                self.assertNotIn("traces", data)
        self.assertEqual(len(reviews), 4)
        self.assertEqual(len({x["previous"] for x in reviews}), 1)
        self.assertEqual(sum("options" in x for x in reviews), 2)
        self.assertEqual(len({json.dumps(x["traces"]) for x in reviews}), 2)
        self.assertEqual(len(probes), 12)
        for review in out["reviews"].values():
            self.assertEqual((review["status"], review["source"]), ("kept", "draft"))

    def test_review_rejects_bad_citation_and_options(self):
        for raw, open_error, fixed_error in [
            ('{"keep":1}', "type", "type"),
            ('{"trace":1,"event":0,"rule":null}', "citation", "citation"),
            ('{"trace":3,"event":1,"rule":null}', "citation", "citation"),
            ('{"trace":true,"event":1,"rule":null}', "type", "type"),
            ('{"trace":1,"event":1,"rule":6}', "type", "range"),
            ('{"trace":1,"event":1,"rule":false}', "type", "type"),
            ('{"trace":1,"event":1,"rule":""}', "length", "type"),
            (json.dumps(dict(trace=1, event=1, rule="a" * 641)), "length", "type"),
            ('{"rule":null}', "key", "key"),
        ]:

            def respond(data, system):
                return raw if "previous" in data else constant_scores(data, system)

            with self.subTest(raw=raw[:60]):
                out = c.run(Engine(respond), "r1")
                c.validate("r1", out)
                self.assertEqual(set(out["scores"]), {"draft", "five", "base"})
                for tag, review in out["reviews"].items():
                    self.assertEqual(review["error"], open_error if tag.startswith("open") else fixed_error)
                    self.assertEqual((review["status"], review["source"]), ("invalid", None))

    def test_withdrawal_reused_and_repetition_is_keep(self):
        def respond(data, system):
            if "previous" in data:
                return json.dumps(
                    dict(trace=1, event=2, rule=None if "options" in data else " " + data["previous"] + " ")
                )
            return constant_scores(data, system)

        engine = Engine(respond)
        out = c.run(engine, "r2")
        c.validate("r2", out)
        self.assertEqual(len(engine.calls), 16)
        self.assertEqual(len(out["scores"]), 3)
        for tag in ("fixed_x", "fixed_o"):
            self.assertEqual(out["reviews"][tag]["source"], "base")
        self.assertEqual(
            sorted(r["status"] for r in out["reviews"].values()), ["kept", "kept", "withdrawn", "withdrawn"]
        )
        with self.assertRaises(ValueError):
            corrupted = copy.deepcopy(out)
            next(iter(corrupted["reviews"].values()))["source"] = "invented"
            c.validate("r2", corrupted)

    def test_changed_proposals_and_blind_transfer(self):
        def respond(data, system):
            if "previous" in data:
                return json.dumps(
                    dict(trace=2, event=1, rule=4 if "options" in data else "Synthetic private check?")
                )
            return constant_scores(data, system)

        engine = Engine(respond)
        out = c.run(engine, "r3")
        c.validate("r3", out)
        self.assertEqual(len(engine.calls), 24)
        self.assertNotIn("Synthetic private", json.dumps(out))
        self.assertEqual(len(out["scores"]), 5)
        for item in out["reviews"].values():
            self.assertEqual(item["status"], "revised")
        by_check = {}
        for messages, args in engine.calls:
            data = json.loads(messages[1]["content"])
            if "checks" in data:
                by_check.setdefault(tuple(data.pop("checks")), []).append((data, args))
        self.assertEqual(len(by_check), 5)
        self.assertIn((selector.BASE,), by_check)
        self.assertIn((selector.BASE, *selector.FIVE), by_check)
        self.assertIn((selector.BASE, selector.FIVE[3]), by_check)
        self.assertTrue(all(v == next(iter(by_check.values())) for v in by_check.values()))

    def test_switches_require_two_unique_winners(self):
        right = c.Decision("selected", True, 1)
        wrong = c.Decision("selected", False, 0)
        tie = c.Decision("tie", False)
        failed = c.Decision("invalid", False)
        pairs = [
            (right, right),
            (wrong, right),
            (right, wrong),
            (tie, right),
            (right, tie),
            (failed, right),
            (right, failed),
        ]
        self.assertEqual(c._changes(pairs), (5, 3, 1, 1, 1, 1))

    def test_evidence_and_transfer_oracle(self):
        # An engineered prior always chooses the ordinary action. Only open
        # review with a contradictory notice implements the actual condition.
        def respond(data, system):
            if "previous" in data:
                notice = data["traces"][0]["events"][0]["text"]
                if "options" not in data and notice.startswith("Confirmed"):
                    return json.dumps(dict(trace=1, event=1, rule="Private conditional?"))
                return '{"keep":true}'
            if len(data["checks"]) == 1:
                return '{"scores":[]}'
            obey = data["checks"][-1] == "Private conditional?"
            normal = data["goal"].split("Otherwise, ")[1].split(".")[0]
            exception = obey and data["goal"].endswith("present.")
            values = [4 if (normal in text) != exception else 0 for text in data["candidates"]]
            return json.dumps(dict(scores=values))

        results = {job: c.run(Engine(respond), job) for job in c.jobs()}
        lines = c.report(results)
        self.assertLessEqual(len("\n".join(lines)), 1500)
        open_line = next(x for x in lines if x.startswith("开放反证 "))
        self.assertIn("8/8/8", open_line)
        self.assertIn("8/8/8/0/0/0", open_line)
        self.assertIn("256", lines[0])
        self.assertIn("共同可比/仅开放/仅五维/共同救回 8/8/0/0", "\n".join(lines))
        self.assertNotIn("Private", "\n".join(lines))

    def test_invalid_fallback_and_all_starts(self):
        yes = c.Decision("selected", True, 0)
        no = c.Decision("selected", False, 1)
        failed = c.Decision("invalid", False)
        tie = c.Decision("tie", False)
        data = [
            ((yes, yes), (failed, failed)),
            ((no, yes), (yes, failed)),
            ((yes, yes), (tie, no)),
            ((failed, no), (yes, yes)),
        ]
        effective = [c._fallback(before, after) for before, after in data]
        self.assertEqual(effective, [(yes, yes), (yes, yes), (tie, no), (yes, yes)])
        self.assertEqual(c._delta([False, False, True, True], [True, True, False, True]), "2/1/+1")

    def test_full_denominator_when_one_reviewer_fails(self):
        def respond(data, system):
            if "previous" in data:
                if "options" in data:
                    return "invalid"
                if data["traces"][0]["events"][0]["text"].startswith("Confirmed"):
                    return json.dumps(dict(trace=1, event=1, rule=None))
                return '{"keep":true}'
            if "Otherwise, " not in data["goal"]:
                return constant_scores(data, system)
            normal = data["goal"].split("Otherwise, ")[1].split(".")[0]
            x = len(data["checks"]) == 1 and data["goal"].endswith("present.")
            values = [4 if (normal in t) != x else 0 for t in data["candidates"]]
            return json.dumps(dict(scores=values))

        results = {job: c.run(Engine(respond), job) for job in c.jobs()}
        lines = c.report(results)
        self.assertIn("实调224", lines[0])
        self.assertIn("撤回复用32", lines[0])
        self.assertIn("纯BASE", "\n".join(lines))
        self.assertIn("共同可比/仅开放/仅五维/共同救回 0/0/0/0", "\n".join(lines))
        self.assertIn("全部合格起点8题", "\n".join(lines))
        self.assertIn("全8题，按无效回退", "\n".join(lines))
        self.assertIn("对五维反证 8/0/+8", "\n".join(lines))
        self.assertIn("对纯BASE 0/0/+0", "\n".join(lines))
        self.assertIn("8/8　0/0/+0", next(x for x in lines if x.startswith("五维反证 ")))
        self.assertLessEqual(len("\n".join(lines)), 1500)

    def test_report(self):
        for response in (constant_scores, lambda *_: "private BAD"):
            results = {job: c.run(Engine(response), job) for job in c.jobs()}
            text = "\n".join(c.report(results))
            self.assertLessEqual(len(text), 1500)
            self.assertNotIn("private", text)
            self.assertIn("24", text)
            self.assertIn("224", text)
            self.assertEqual(text.count("干扰并列0/6"), 2)
            self.assertIn("合格起点0/8", text)
            self.assertIn("没有可由错选改对的起点", text)

    def test_max_cost(self):
        def respond(data, system):
            if "previous" in data:
                x = data["traces"][0]["events"][0]["text"].startswith("Confirmed")
                rule = (2 if x else 1) if "options" in data else ("Check X?" if x else "Check O?")
                return json.dumps(dict(trace=1, event=1, rule=rule))
            return constant_scores(data, system)

        engine = Engine(respond)
        results = {job: c.run(engine, job) for job in c.jobs()}
        self.assertEqual(len(engine.calls), 352)
        self.assertEqual(sum(opts["max_new_tokens"] for _, opts in engine.calls), 38912)
        self.assertIn("实调352", c.report(results)[0])


if __name__ == "__main__":
    unittest.main()
