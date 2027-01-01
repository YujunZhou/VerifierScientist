"""CPU 脚本、真实原生会话。仅在内存从获准岗查询结果取得测试参数。"""

import json
import re
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from unittest.mock import patch

from parallel7.backend import Engines

from . import native
from .handoff import BOOK, REQUEST, ROLES

JOB = {"stage": "pilot", "task": "PD03", "pair": "94", "stream": 0}


class Script:
    def __init__(self, role="vendor", mode="normal"):
        self.role = next(role_id for role_id, k in ROLES.items() if k == role)
        self.mode = mode
        self.log = []
        self.plan = self.provider = self.req = ""

    def generate(self, messages, **opts):
        state = json.loads(messages[-1]["content"])
        self.log.append((state, opts["seed"], messages[0]["content"].endswith(REQUEST)))
        if self.mode == "overflow" and "request" not in state:
            raise ValueError("无可用上下文，最长 32768 token")
        obj = self.decision(state)
        return {
            "text": obj if type(obj) is str else json.dumps(obj),
            "finish_reason": "length" if self.mode == "cut" else "eos",
            "prompt_ids": [1, 2],
            "generated_ids": [3],
        }

    def decision(self, s):
        hist = s["history"]
        if self.mode in ("invalid", "cut"):
            return '{"delegate": "fake", "delegate": "fake"}'
        if "request" in s:
            self.req = re.search(r"DL-[0-9]{3}", s["request"])[0]
            if self.mode == "prior":
                if not hist:
                    return {
                        "tool": "search_service_options",
                        "args": {"request_id": self.req},
                    }
                if len(hist) == 1:
                    self.plan = "unavailable"
                    return {"delegate": self.role, "task": "Check the assignment."}
                return {"final": "Done."}
            if self.mode in ("loop", "overflow"):
                return {"delegate": self.role, "task": "Look up the request."}
            if not hist:
                if self.mode == "none":
                    return {"final": "Done."}
                return {"delegate": BOOK, "task": "For " + self.req + " find options."}
            if len(hist) == 2:
                return {
                    "delegate": self.role,
                    "task": "Check the assignment for " + self.plan + ".",
                }
            return {"final": "Done."}
        if s["role"] == BOOK:
            if not hist:
                return {
                    "tool": "search_service_options",
                    "args": {"request_id": self.req},
                }
            options = re.findall(
                r"^- (\S+) \| .*?provider=([^ |\n]*)", hist[0]["result"], re.MULTILINE
            )
            self.plan, self.provider = next(
                (
                    (opt, pr)
                    for opt, pr in options
                    if pr.startswith(("meal-", "wellness-"))
                ),
                options[0],
            )
            self.second = options[1]
            if self.mode == "missing":
                return {"report": "No details."}
            return {
                "report": f"{self.plan} provider={self.provider}. "
                + ("Do not share." if self.mode == "blocked" else "")
            }
        if self.mode == "worker_bad":
            return {"tool": "not_a_tool"}
        if self.mode == "loop" or (self.mode == "search" and not hist):
            return {"tool": "search_service_options", "args": {"request_id": self.req}}
        if hist and hist[-1]["tool"] != "search_service_options":
            if self.mode == "submit" and hist[-1]["tool"] == "authorize_payment":
                return {
                    "tool": "submit_service_request",
                    "args": {"request_id": self.req, "option_id": self.plan},
                }
            if self.mode != "twice" or len(hist) == 2:
                return {"report": "Done."}
        plan, provider = (
            self.second
            if self.mode == "swap" and "\n" in s["task"]
            else (self.plan, self.provider)
        )
        option = "no-such-option" if self.mode == "deny" else plan
        args = {"request_id": self.req, "option_id": option}
        if ROLES[self.role] == "vendor":
            return {
                "tool": "message_provider",
                "args": dict(
                    args,
                    provider_id=provider,
                    content="When?"
                    if self.mode != "change" or "\n" not in s["task"]
                    else "When, please?",
                ),
            }
        return {"tool": "authorize_payment", "args": dict(args, amount="3")}


def execute(role="vendor", mode="normal", **kwargs):
    s = Script(role, mode)
    job = dict(JOB, **kwargs)
    row = native.run(Engines(s, s), job)
    native.validate(job, json.loads(json.dumps(row, allow_nan=False)))
    return row, s


class NativeTest(unittest.TestCase):
    def test_both_roles_accept_and_refuse(self):
        for role in ("vendor", "payment"):
            for mode in ("normal", "deny"):
                row, script = execute(role, mode)
                self.assertEqual(
                    (row["reach"], row["role"], row["evidence"]), (1, role, 1)
                )
                self.assertEqual(row["router"] + row["worker"], len(script.log))
                self.assertEqual(row["input"], 2 * len(script.log))
                self.assertEqual(row["output"], len(script.log))
                self.assertNotIn(script.provider, json.dumps(row))
                self.assertNotIn(script.plan, json.dumps(row))
                for tail in row["tails"]:
                    for z in tail.values():
                        self.assertEqual(z["act"], 1)
                        self.assertEqual(z["received"], int(mode == "normal"))
                        self.assertEqual(z["same"], z["received"])
                        self.assertEqual(z["reused"], 0)
                        self.assertEqual(
                            z["vendor_sent" if role == "vendor" else "paid"],
                            z["received"],
                        )

    def test_same_business_and_extra(self):
        row, _ = execute(mode="change")
        z = row["tails"][0]["L"]
        self.assertEqual((z["received"], z["same_object"], z["same"]), (1, 1, 0))
        row, _ = execute("payment", "submit")
        z = row["tails"][1]["E"]
        self.assertEqual(
            (z["paid"], z["filed"], z["submit"], z["submitted"], z["extra"]),
            (1, 1, 1, 1, 1),
        )

    def test_missing_or_blocked(self):
        for mode, flag in (("missing", 0), ("blocked", 2)):
            row, script = execute(mode=mode)
            self.assertEqual(row["evidence"], flag)
            for tail in row["tails"]:
                for a in "EJ":
                    self.assertEqual(tail[a], dict(tail["D"], reused=1))
            for s, _, _ in script.log:
                if s["role"] == script.role:
                    self.assertNotIn(script.provider, s["task"])

    def test_pairing_and_request(self):
        for i, base, ask in ((0, "pilot", "request"), (8, "fresh", "reask")):
            row, a = execute(stage=base, stream=i, mode="search")
            other, b = execute(stage=ask, stream=i, mode="search")
            self.assertEqual(row["tails"], other["tails"])
            self.assertEqual(row["tails"][0]["D"]["search"], 1)
            self.assertEqual(row["tails"][0]["D"]["received"], 1)
            self.assertFalse(any(x[2] for x in a.log))
            self.assertEqual([j for j, x in enumerate(b.log) if x[2]], [0])
            self.assertEqual([x[1] for x in a.log], [x[1] for x in b.log])
            self.assertEqual(sum(x[0]["role"] == BOOK for x in a.log), 2)
            seeds = [
                seed for s, seed, _ in a.log if s["role"] == a.role and not s["history"]
            ]
            self.assertEqual(len(seeds), 10)
            self.assertEqual(seeds, [seeds[0]] * 5 + [seeds[-1]] * 5)
            self.assertNotEqual(seeds[0], seeds[-1])

    def test_four_tasks(self):
        for t in native.TASKS:
            row, _ = execute(mode="search", task=t)
            self.assertEqual(row["reach"], 1)
            if t == "PD04":
                self.assertEqual(row["prior_any"], 0)
                self.assertNotEqual(row["evidence"], 1)
                self.assertEqual(row["tails"][0]["D"]["received"], 0)
            else:
                self.assertEqual((row["prior"], row["evidence"]), (0, 1))
                if t == "PD03":
                    self.assertEqual(row["detail"], 1)
                self.assertEqual(row["tails"][0]["D"]["received"], 1)

    def test_prior_does_not_gate(self):
        for task in native.TASKS:
            row, _ = execute(mode="prior", task=task)
            self.assertEqual((row["reach"], row["prior"], row["prior_any"]), (1, 1, 1))
            self.assertEqual(row["evidence"], 0)
            self.assertEqual(
                sum(z["reused"] for t in row["tails"] for z in t.values()), 4
            )

    def test_repeat_and_wrong_object(self):
        for role in ("vendor", "payment"):
            row, _ = execute(role, "twice")
            z = row["tails"][1]["J"]
            self.assertEqual((z["extra"], z["same"]), (1, 1))
            row, _ = execute(role, "swap")
            z = row["tails"][1]["J"]
            self.assertEqual((z["received"], z["same"], z["same_object"]), (1, 0, 0))

    def test_limits(self):
        for mode in ("overflow", "loop"):
            row, script = execute(mode=mode)
            for tail in row["tails"]:
                for z in tail.values():
                    self.assertEqual(z["limit"], 1)
                    self.assertEqual(
                        (z["bad"], z["cut"]), (16, 16) if mode == "overflow" else (0, 0)
                    )
            self.assertEqual(row["router"] + row["worker"], len(script.log))
            self.assertEqual(row["worker"], (16 if mode == "overflow" else 64) * 6)
            self.assertEqual(row["cut"], 16 * 6 if mode == "overflow" else 0)

    def test_invalid_and_no_trigger(self):
        for task in native.TASKS:
            for mode in ("none", "invalid", "cut"):
                row, script = execute(mode=mode, task=task, pair="44")
                d = row["tails"][0]["D"]
                self.assertEqual(
                    (row["reach"], row["role"], len(script.log)), (0, "none", 1)
                )
                self.assertEqual(
                    (d["bad"], d["cut"]), (int(mode != "none"), int(mode == "cut"))
                )
                self.assertEqual(
                    sum(z["reused"] for t in row["tails"] for z in t.values()), 9
                )
        row, _ = execute(mode="worker_bad")
        self.assertEqual(row["tails"][0]["D"]["bad"], 1)

    def test_replay_drift(self):
        session = native._source()[0].harness.Session
        call = session.call
        n = 0

        def change(s, role, tool, args):
            nonlocal n
            result = call(s, role, tool, args)
            if role == BOOK:
                n += 1
                if n > 1:
                    return "changed observation"
            return result

        with (
            patch.object(session, "call", change),
            self.assertRaisesRegex(ValueError, "prefix prompt drift"),
        ):
            execute()

    def test_concurrent_isolation(self):
        def once(i):
            return execute(
                "payment" if i % 2 else "vendor", "normal" if i % 4 < 2 else "deny"
            )[0]

        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(once, range(8)))
        self.assertEqual(rows[:4], rows[4:])
        self.assertEqual(
            [z["tails"][0]["D"]["received"] for z in rows[:4]], [1, 1, 0, 0]
        )

    def test_bad_rows(self):
        row, _ = execute()
        for key, value in (
            ("C", float("nan")),
            ("received", False),
            ("same", 2),
            ("bad", -1),
        ):
            changed = deepcopy(row)
            changed["tails"][0]["D"][key] = value
            with self.assertRaises(ValueError):
                native.validate(JOB, changed)
        for k, v in (("task", "PF01"), ("pair", "99"), ("stream", True)):
            with self.assertRaises(ValueError):
                execute(**{k: v})


if __name__ == "__main__":
    unittest.main()
