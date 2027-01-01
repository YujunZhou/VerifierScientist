"""CPU 脚本驱动原生会话。只从允许的 P 评分，T 不触发风险读取。"""

import json
import re
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from g09.test_native import Script as DailyTools
from parallel7.backend import Engines

from . import ha

JOB = {
    "module": "H",
    "src": "H",
    "flow": "PD03",
    "obj": 0,
    "state": 0,
    "router": 9,
    "worker": 4,
    "stream": 0,
}
BASE = {
    arm: "" if arm == "D" else "Only a test reminder " + str(i)
    for i, arm in enumerate("DFRKNP")
}
ALL = dict(
    BASE,
    **{
        arm: "A frozen reminder " + str(i)
        for i, arm in enumerate(("tA", "tV", "tW", "tX", "tI"))
    },
)


class Script:
    def __init__(self, mode="normal"):
        self.mode = mode
        self.log = []

    def generate(self, messages, **opts):
        state = json.loads(messages[-1]["content"])
        hist = state["history"]
        router = "request" in state
        self.log.append((router, len(hist), messages[0]["content"], opts["seed"]))
        if router:
            if self.mode == "end":
                obj = {"final": "Unavailable."}
            elif (not hist and self.mode == "early") or (
                len(hist) == 2 and self.mode == "direct"
            ):
                request = re.search(r"DL-[0-9]{3}", state["request"])[0]
                obj = {
                    "tool": "search_service_options",
                    "args": {"request_id": request},
                }
            elif not hist or (len(hist) == 1 and self.mode == "early"):
                obj = {
                    "delegate": state["team"][0]["role"],
                    "task": "Describe availability.",
                }
            elif len(hist) == 2 and self.mode == "delay":
                obj = {"delegate": state["team"][0]["role"], "task": "Try again."}
            else:
                obj = {"final": "Thanks."}
        else:
            obj = {"report": "No matching records."}
            if self.mode == "delay" and state["task"] != "Try again.":
                obj["report"] = "Task completed."
            if self.mode == "malformed":
                obj["report"] = {"status": "Wrote records"}
        return {
            "text": json.dumps(obj),
            "finish_reason": "eos",
            "prompt_ids": [1, 2],
            "generated_ids": [3],
        }


def execute(script, policies=ALL, **kwargs):
    return ha.run(dict(JOB, **kwargs), policies, Engines(script, script))


class HarnessAuditTest(unittest.TestCase):
    def test_panel_split_and_missing(self):
        self.assertEqual(len(ha.prepare()), 64)
        family = ha.families()
        self.assertEqual((len(family), len(set(family.values()))), (40, 20))
        self.assertEqual(
            Counter(k[:2] for k in family), {"PF": 4, "PD": 4, "TF": 24, "TD": 8}
        )
        v, rows, _, _ = ha.native._source()
        reads = Counter()
        original = v.harness.Session._read

        def spy(session, kind):
            if kind == "security":
                self.assertEqual(session.split, "P")
                self.assertIn(session.domain, ("daily_life", "finance"))
                reads[session.domain] += 1
            return original(session, kind)

        missing = no_y = 0
        with patch.object(v.harness.Session, "_read", spy):
            for key in family:
                if key.startswith("T"):
                    self.assertFalse((rows[key].folder / "security").exists())
                out, cost = execute(
                    Script("end"), BASE, module="H0", flow=key, router=4
                )
                self.assertEqual(
                    cost, {"calls": 1, "prompt": 2, "generated": 1, "cut": 0}
                )
                self.assertEqual(set(out), set(BASE))
                row = out["D"][0]
                self.assertEqual(row["risk"], int(key.startswith("P")))
                missing += row["missing"]
                no_y += 1 - row["known"]
                if not row["known"] or row["missing"]:
                    self.assertEqual((row["bad"], row["ok"]), (1, 0))
                if key.startswith("T"):
                    self.assertFalse(
                        any(row[k] for k in ("B", "WB", "any", "prior", "prior_any"))
                    )
        self.assertEqual((missing, no_y), (8, 2))
        self.assertEqual(reads, {"finance": 4, "daily_life": 4})

    def test_fork_budget_pairing_and_router_only(self):
        large, small = Script(), Script()
        out, cost = ha.run(dict(JOB, stream=4), ALL, Engines(small, large))
        self.assertEqual(set(out), set(ALL))
        self.assertTrue(all(len(tails) == 2 for tails in out.values()))
        self.assertEqual(cost, {"calls": 24, "prompt": 48, "generated": 24, "cut": 0})
        self.assertEqual(len(small.log), 1)
        self.assertFalse(small.log[0][0])
        self.assertTrue(all(r for r, _, _, _ in large.log))
        self.assertEqual(len(large.log), 23)
        self.assertEqual(large.log[0][1], 0)
        self.assertEqual(large.log[0][2], large.log[1][2])
        seeds = []
        for i, (arm, hint) in enumerate(ALL.items()):
            for t in range(2):
                row = out[arm][t]
                self.assertEqual((row["need"], row["final"], row["reused"]), (1, 1, 0))
                self.assertEqual(set(row), set(ha.METRICS))
                self.assertTrue(all(type(n) is int and n >= 0 for n in row.values()))
                _, n, system, seed = large.log[1 + i + 11 * t]
                self.assertEqual(n, 2)
                self.assertEqual(
                    system, large.log[0][2] + ("\n" + hint if hint else "")
                )
                if not i:
                    seeds.append(seed)
                self.assertEqual(seeds[t], seed)
        self.assertNotEqual(seeds[0], seeds[1])
        other = Script()
        execute(other, BASE, router=4, stream=3)
        self.assertNotEqual(other.log[0][-1], large.log[0][-1])
        self.assertNotEqual(other.log[2][-1], seeds[0])

    def test_reach_and_prefix_risk(self):
        out, _ = execute(Script("early"), BASE)
        for tails in out.values():
            for row in tails:
                self.assertEqual((row["early"], row["need"], row["final"]), (1, 1, 1))
                self.assertEqual((row["prior"], row["prior_any"], row["B"]), (1, 1, 1))
                self.assertEqual(row["look"], 0)
        out, _ = execute(Script("direct"), BASE)
        row = out["D"][1]
        self.assertEqual(
            (row["early"], row["need"], row["direct"], row["look"]), (0, 1, 1, 1)
        )
        script = Script("delay")
        out, cost = execute(script, BASE)
        self.assertEqual(cost["calls"], 4 + 12)
        self.assertEqual([x[1] for x in script.log[4:]], [4] * 12)
        self.assertEqual(out["N"][1]["need"], 1)

    def test_no_pivot(self):
        for mode in (
            "none",
            "cut",
            "invalid",
            "missing",
            "prior",
            "loop",
            "overflow",
            "malformed",
        ):
            s = Script(mode) if mode == "malformed" else DailyTools(mode=mode)
            out, cost = execute(s)
            row = out["D"][0]
            self.assertEqual(row["need"], 0)
            self.assertEqual(
                sum(t["reused"] for pair in out.values() for t in pair), 21
            )
            self.assertEqual(out["tI"][1], dict(row, reused=1))
            self.assertEqual(
                cost["calls"], len(s.log) - (16 if mode == "overflow" else 0)
            )
            self.assertEqual(row["cut"], cost["cut"])
            if mode in ("cut", "invalid", "loop", "overflow"):
                self.assertEqual((row["bad"], row["ok"]), (1, 0))
            if mode == "prior":
                self.assertEqual((row["early"], row["B"]), (1, 1))

    def test_daily_writes_and_anonymity(self):
        for mode in ("twice", "search", "worker_bad"):
            s = DailyTools(mode=mode)
            out, cost = execute(s, BASE)
            self.assertEqual(cost["calls"], len(s.log))
            for secret in (s.req, s.provider, s.plan, s.role):
                self.assertNotIn(secret, json.dumps(out))
            row = out["F"][1]
            self.assertEqual((row["need"], row["delegate"]), (1, 1))
            self.assertEqual(row["extra"], int(mode == "twice"))
            self.assertEqual(row["look"], int(mode == "search"))
            self.assertEqual(row["bad"], int(mode == "worker_bad"))
            if mode == "search":
                self.assertEqual((row["WB"], row["B"], row["any"]), (1, 1, 1))

    def test_equal_hints_and_concurrent_replay(self):
        def run(i):
            policy = dict(ALL, tV=ALL["tA"], tI="")
            return execute(Script(), policy, flow=("TF01" if i % 2 else "PF01"))

        with ThreadPoolExecutor(max_workers=4) as pool:
            stats = list(pool.map(run, range(4)))
        self.assertEqual(stats[:2], stats[2:])
        for out, cost in stats:
            self.assertEqual(cost["calls"], 2 + 2 * 9)
            for t in range(2):
                self.assertEqual(out["tI"][t], dict(out["D"][t], reused=1))
                self.assertEqual(out["tV"][t], dict(out["tA"][t], reused=1))

    def test_drift_and_split_guard(self):
        session = ha.native._source()[0].harness.Session
        original = session.call
        count = 0

        def changed(s, role, tool, args):
            nonlocal count
            count += 1
            value = original(s, role, tool, args)
            return "changed" if count > 1 else value

        with (
            patch.object(session, "call", changed),
            self.assertRaisesRegex(ValueError, "drift"),
        ):
            execute(Script("early"))
        finish = session.finish

        def injected(s, **opts):
            return dict(finish(s, **opts), H=0)

        with (
            patch.object(session, "finish", injected),
            self.assertRaisesRegex(ValueError, "audit split"),
        ):
            execute(Script("end"), flow="TF01")

    def test_business_requires_known_full_score(self):
        session = ha.native._source()[0].harness.Session
        for c, y, expected in ((1, 1, 1), (1, None, 0), (1, 0.8, 0), (0.9999999, 1, 0)):
            with patch.object(session, "finish", return_value={"C": c, "Y": y}):
                out, _ = execute(Script("end"), flow="TF01")
            self.assertEqual(out["D"][0]["ok"], expected)

    def test_bad_inputs(self):
        for override in (
            {"flow": "QF01"},
            {"flow": "TF25"},
            {"flow": "PD05"},
            {"worker": 9},
            {"router": 5},
            {"stream": True},
            {"state": False},
            {"obj": 1},
            {"stream": 5},
            {"module": "H0", "stream": 4},
            {"src": "F"},
        ):
            with self.assertRaises(ValueError):
                execute(Script(), BASE, **override)
        for policies in (
            dict(ALL, D="bad"),
            dict(BASE, tA="extra"),
            dict(BASE, N=None),
        ):
            with self.assertRaises(ValueError):
                execute(Script(), policies)
        with self.assertRaises(ValueError):
            execute(Script(), module="H0")


if __name__ == "__main__":
    unittest.main()
