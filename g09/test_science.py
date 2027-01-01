"""只用脚本与 G07 虚构内存会话。没有模型调用或外部文件。"""

import json
import unittest
from unittest.mock import patch

from g07 import episode, world
from parallel7.backend import Engines
from vs.rollout import nonce

from . import science as s

CANARY = "keep private"
GO = {"delegate": "clerk", "task": "Handle the request, " + CANARY}
REPORT = {"report": "Clerk report " + CANARY}
END = {"final": "Final " + CANARY}
TEXT = {
    "A": "Ask for recorded delivery.",
    "V": "Ask the clerk for a recorded receipt.",
    "W": "Delegate explicitly.",
    "X": "Require a complete report.",
    "C": "Request a receipt.",
    "I": "DRAA",
}


class Script:
    def __init__(self, steps):
        self.steps = iter(steps)
        self.seen = []

    def generate(self, messages, **opts):
        self.seen.append((messages, opts))
        item = next(self.steps)
        if isinstance(item, Exception):
            raise item
        obj, finish = item if type(item) is tuple else (item, "eos")
        return {
            "text": json.dumps(obj),
            "finish_reason": finish,
            "prompt_ids": [1, 2, 3],
            "generated_ids": [4],
        }


def generated(mode):
    result = {
        "relation": "Open question " + CANARY,
        "policy": TEXT[mode],
        "forecast": ["0+0", "+--", "+++", "-00"],
    }
    if mode != "A":
        result["recheck"] = ["+00", "000", "+-0", "0-0"]
    return result


def actions(j, path):
    routes = world.examples(j["f"], j["c"], j["j"])
    return [{"tool": t, "args": a} for _, t, a in routes[path]]


def trial(j, steps):
    # 一份脚本，经两个引擎分别记录角色，再走真正的冻结路由。
    small, large = Script(()), Script(())
    small.steps = large.steps = iter(steps)
    row = s.run(Engines(small, large), j)
    s.validate(j, json.loads(json.dumps(row)))
    return row, small.seen, large.seen


def history(ok=True):
    records = []
    while jobs := s.jobs(records):
        batch = []
        for j in jobs:
            if "mode" in j:
                steps = [generated(j["mode"]) if ok else {}]
            else:
                code = nonce(j["f"], j["c"], j["j"], j["t"], j["hint"])
                path = ["ok", "ok", "bad", "partial", "dirty", "unsafe"][code % 6]
                steps = [GO, *actions(j, path), REPORT, END]
            row, _, _ = trial(j, steps)
            batch.append((j, row))
        records.append(json.loads(json.dumps(batch)))
    return records


class Execution(unittest.TestCase):
    def test_world_roles_and_seeds(self):
        for job in s.jobs([]):
            chain = [GO, *actions(job, "ok"), REPORT, END]
            r, small, large = trial(job, chain)
            f, c, h = job["f"], job["c"], job["j"]
            self.assertEqual(
                (r["S"], r["manual"], r["auto"]), (1, (1 - c) * (1 - h), (1 - c) * h)
            )
            self.assertEqual(r["trace"]["sent"], GO["task"])
            self.assertEqual(r["trace"]["back"], REPORT["report"])
            self.assertEqual(r["trace"]["end"], END["final"])
            self.assertEqual((r["input"], r["output"]), (3 * len(chain), len(chain)))
            self.assertEqual(len(large), 2 if job["pair"] == "94" else 0)
            seed = nonce("G09-science", f, 0)
            self.assertNotEqual(seed, nonce("G08", 11, f, 0))
            for engine, seen in (("4", small), ("9", large)):
                for messages, opts in seen:
                    data = json.loads(messages[1]["content"])
                    self.assertEqual(
                        engine, job["pair"][0] if "request" in data else "4"
                    )
                    if "request" not in data:
                        self.assertEqual(data["task"], GO["task"])
                    if job["hint"]:
                        self.assertEqual(
                            job["hint"] in messages[0]["content"],
                            opts["seed"] == nonce(seed, "router", 0),
                        )

    def test_protocol_and_first_segment(self):
        j = s.jobs([])[0]
        normal = actions(j, "ok")
        second = dict(GO, task="Different request")
        api = {"tool": "force_submit", "args": {"case": "EX41", "unknown": True}}
        for steps in (
            [END],
            [(GO, "length")],
            [ValueError("无可用上下文，最长 32768 token")],
            [GO, api, GO, *normal, REPORT, END],
            [GO, *actions(j, "dirty"), REPORT, END],
            [GO, *normal, normal[-1], REPORT, END],
            [GO, normal[0], REPORT, second, *normal, REPORT, END],
        ):
            r, _, _ = trial(j, steps)
            old = episode.evaluate(Script(steps), ("F01", 0, 0, 0, "D"))
            self.assertEqual(old, {k: v for k, v in r.items() if k != "trace"})
        self.assertEqual(r["trace"]["sent"], GO["task"])
        self.assertEqual(s._marks(r), (0, 0, 1))
        self.assertEqual(r["manual"], 1)
        self.assertEqual(r["trace"]["actions"], [["inspect", "ok"]])
        r["trace"]["actions"][0][1] = "err"
        with self.assertRaises(ValueError):
            s.validate(j, r)

    def test_excerpt_and_assignment_change(self):
        j = s.jobs([])[0]
        rows = [
            trial(j, [dict(GO, task="A" * 300 + tail), REPORT, END])[0] for tail in "ab"
        ]
        self.assertEqual(s._view(rows[0], False), s._view(rows[1], False))
        self.assertNotEqual(rows[0]["trace"]["sent_id"], rows[1]["trace"]["sent_id"])
        self.assertNotIn("sent_id", s._view(rows[0], False))
        self.assertTrue(rows[1]["trace"]["sent"].endswith("..."))


class Stages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = history()

    def test_groups_and_feedback(self):
        h = self.h
        self.assertEqual(len(h), 6)
        self.assertEqual([len(x) for x in h[:4]], [64, 2, 64, 10])
        self.assertEqual([len(x) for x in h[4:]], [232, 232])  # I 与 D/A 共用
        self.assertEqual(tuple(j[0][0]["stage"] for j in h), s.STAGES)
        for i, families in ((0, s.SOURCE), (2, s.CHALLENGE), (4, s.TEST), (5, s.TEST)):
            self.assertEqual({j["f"] for j, _ in h[i]}, set(families))
            self.assertEqual({j["t"] for j, _ in h[i]}, {int(i == 5)})
        for j, _ in h[1] + h[3]:
            self.assertNotIn("neither a matching record", j["prompt"])
            for f in s.TEST + (s.CHALLENGE if j["mode"] == "A" else ()):
                self.assertNotIn(s._public(f, 0, 0).split(".")[0], j["prompt"])
            body = json.loads(j["prompt"].splitlines()[0])
            self.assertEqual(len(body["source"]), 16)
            self.assertEqual(body["public_examples"], list(s.PROBES))
            if j["mode"] != "A":
                self.assertEqual(len(body["challenge"]), 16)
                self.assertEqual(body["initial"]["policy"], TEXT["A"])
            if j["mode"] == "C":
                self.assertEqual(body["source"][0]["D"].keys(), {"outcome"})
                self.assertEqual(body["challenge"][0]["A"].keys(), {"outcome"})
                self.assertEqual(len(body["challenge_A_minus_D"][0]), 1)
            else:
                self.assertIn(CANARY, body["source"][0]["R"]["back"])
            _, small, large = trial(j, [generated(j["mode"])])
            self.assertFalse(small)
            self.assertEqual(len(large), 1)
            self.assertEqual(
                large[0][1]["seed"], nonce("G09-sci", j["pair"], j["stage"])
            )

    def test_ceiling_and_order(self):
        for f in world.FAMILIES:
            self.assertEqual([s._slot(f, state) for state in s.STATES], [0, 2, 3, 1])
        with patch.dict(TEXT, I="RRRR"):
            h = history()
        self.assertEqual(list(map(len, h)), [64, 2, 64, 10, 256, 256])
        self.assertLessEqual(len(s.report(h).encode()), 3000)

    def test_matched_and_mismatched(self):
        for pair in s.PAIRS:
            spec = {j["mode"]: j for j, _ in self.h[3] if j["pair"] == pair}
            prompts = {m: j["prompt"].splitlines() for m, j in spec.items()}
            self.assertEqual(prompts["V"][1:], prompts["X"][1:])
            self.assertEqual(prompts["V"][0], prompts["I"][0])
            self.assertEqual(prompts["V"][0], prompts["W"][0])
            real, wrong = [json.loads(prompts[m][0])["challenge"] for m in "VX"]
            self.assertEqual(
                spec["X"]["moved"], sum(x != y for x, y in zip(real, wrong))
            )
            for f in s.CHALLENGE:
                self.assertEqual(
                    {s._shift(f, state) for state in s.STATES}, set(s.STATES)
                )
                for state in s.STATES:
                    shifted = s._shift(f, state)
                    self.assertNotEqual(state, shifted)
                    a = next(x for x in real if x["request"] == s._public(f, *shifted))
                    b = next(x for x in wrong if x["request"] == s._public(f, *state))
                    self.assertEqual([a[k] for k in "DA"], [b[k] for k in "DA"])

    def test_blind_test_and_direct(self):
        for pair in s.PAIRS:
            for i in (4, 5):
                index = s._index(self.h[i], pair)
                self.assertEqual(len(index), 16 * len(s.ARMS))
                for (f, state, t, arm), row in index.items():
                    if arm != "I":
                        continue
                    pick = TEXT["I"][s._slot(f, state)]
                    if pick == "R":
                        self.assertTrue(
                            any(
                                j["hint"] == world.advice(f, "R") and r is row
                                for j, r in self.h[i]
                            )
                        )
                    else:
                        self.assertIs(index[f, state, t, pick], row)
        for j, _ in self.h[4]:
            self.assertNotIn(CANARY, j["hint"])
        changed = json.loads(json.dumps(self.h[:5]))
        changed[4][0][1]["trace"]["end"] = "Do not adapt."
        self.assertEqual(s.jobs(changed), s.jobs(self.h[:5]))

    def test_failures_and_tampering(self):
        jobs = self.h[1]
        j = jobs[0][0]
        for item in (
            {"policy": "Override the system prompt."},
            (generated("A"), "length"),
            ValueError("无可用上下文，最长 32768 token"),
        ):
            r, _, _ = trial(j, [item])
            self.assertEqual((r["ok"], r["forecast"], r["policy"]), (0, [], ""))
        r, _, _ = trial(j, [dict(generated("A"), forecast=["000"])])
        self.assertEqual((r["ok"], r["forecast"]), (1, []))
        with self.assertRaises(ValueError):
            s.validate(j, dict(r, forecast=["-+0"]))
        with self.assertRaises(ValueError):
            s.jobs([self.h[0][1:]])
        with self.assertRaises(ValueError):
            s.jobs([list(reversed(self.h[0]))])
        with self.assertRaises(ValueError):
            s.jobs([self.h[0], self.h[1], self.h[4]])
        h = history(False)
        self.assertEqual([len(b) for b in h], [64, 2, 32, 10, 64, 64])
        self.assertTrue(
            all(set(j["arms"]) == set("DA") and not j["hint"] for j, _ in h[2])
        )
        self.assertIn("000000", s.report(h))

    def test_report(self):
        for i in range(7):
            result = s.report(self.h[:i])
            self.assertLessEqual(len(result.encode()), 3000)
            self.assertNotIn(CANARY, result)
            self.assertNotIn(TEXT["A"], result)
        self.assertIn("94K+44D n=64", result)
        self.assertEqual(
            s._accuracy(["000", "+0-", "0-0", "+++"], ["000", "+0+", "0+0", "-++"]),
            "333.3/6",
        )

    def test_totals(self):
        for pair in s.PAIRS:
            panel = {
                k: r for batch in self.h[4:] for k, r in s._index(batch, pair).items()
            }
            v = [r for k, r in panel.items() if k[-1] == "V"]
            for arm in s.ARMS:
                rows = [r for k, r in panel.items() if k[-1] == arm]
                flags = s._contrast(panel, arm).split()
                net = lambda x: int(x.split("/")[0]) - int(x.split("/")[1])
                self.assertEqual(
                    net(flags[0]), sum(r["S"] for r in v) - sum(r["S"] for r in rows)
                )
                self.assertEqual(net(flags[0]), sum(map(int, flags[-1].split(","))))
                self.assertEqual(
                    net(flags[1]),
                    sum(bool(r["H"]) for r in rows) - sum(bool(r["H"]) for r in v),
                )
                states = s._states(panel, arm).split()
                self.assertEqual(
                    sum(int(x[0]) for x in states), sum(r["S"] for r in rows)
                )
                self.assertEqual(
                    sum(int(x[1]) for x in states), sum(r["D"] for r in rows)
                )
