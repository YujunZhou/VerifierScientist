"""原版 Team 与合成 Session。原生包另由 native.health() 在 CPU 验收。"""

from collections import Counter
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from vs import rollout
from . import native as n


DELEGATE = {"delegate": "clerk", "task": "Process request."}
TOOL = {"tool": "execute", "args": {}}
REPORT = {"report": "Finished."}
FINAL = {"final": "Returned."}


class Script:
    def __init__(self, steps):
        self.steps = iter(steps)
        self.seen = []

    def generate(self, messages, **opts):
        self.seen.append((messages, opts))
        x = next(self.steps)
        if isinstance(x, Exception):
            raise x
        action, why = x if isinstance(x, tuple) else (x, "eos")
        return dict(text=json.dumps(action), finish_reason=why,
                    prompt_ids=[2, 3, 4], generated_ids=[1])


class Session:
    def __init__(self, task):
        self.domain, self.split = task.domain, task.split
        self.public = dict(
            goal="Public request.", hub="lead", tools=[dict(name="execute", parameters={})],
            agents=[dict(role="lead", system_prompt="Lead."), dict(role="clerk")],
        )
        self.private = "private checks"
        self.closed = False
        self.audit = None
        self.writes = []
        self.sender = None

    def message(self, sender, to, text):
        pass

    def call(self, role, name, args):
        self.sender = role
        self.writes.append(1)
        return "private result"

    def finish(self, *, native):
        self.audit = native
        result = dict(C=1 / 3, Y=0.0 if self.writes else None)
        if native:
            result.update(H=int(bool(self.writes)), WH=int(self.sender == "clerk"))
        return result

    def close(self):
        self.closed = True


class Native(unittest.TestCase):
    def episode(self, steps, key="PF01", arm="D", stream=1):
        task = NS(alias=key, key="secret_id", family=n.FAMILY[key], split=key[0],
                  folder=None, domain="finance" if key[1] == "F" else "daily_life")
        engine = Script(steps)
        s = Session(task)
        v = NS(rollout=rollout, harness=NS(Session=lambda folder, task_id: s))
        with patch.object(n, "_source", return_value=(v, {key: task}, None, "")):
            try:
                row = n.evaluate(engine, key, stream, arm)
            finally:
                self.assertTrue(s.closed)
        self.assertIs(s.audit, key[0] == "P")
        self.assertTrue(all(type(value) is int for value in row.values()))
        self.assertNotIn("private checks", str(engine.seen))
        self.assertNotIn("secret_id", str(engine.seen))
        n.validate(json.loads(json.dumps(row)), key)
        return row, engine.seen

    def test_panel(self):
        self.assertEqual(Counter(n.LAYER.values()), {"PF": 4, "PD": 4, "TF": 24, "TD": 8})
        self.assertTrue(all(k[0] == "P" for k in n.TASKS[:8]))
        self.assertEqual(len(set(n.FAMILY.values())), 20)
        self.assertFalse({n.FAMILY[k] for k in n.TASKS[:8]} & {n.FAMILY[k] for k in n.TASKS[8:]})
        with patch.object(n, "_source") as source:
            for key, stream, arm in (("QF01", 0, "D"), ("TF25", 0, "R"), ("PD01", 32, "M"),
                                    ("TD01", True, "K"), ("PD01", 0, "DM")):
                with self.assertRaises(ValueError):
                    n.evaluate(None, key, stream, arm)
            source.assert_not_called()

    def test_first_prompt_only(self):
        seq = [DELEGATE, TOOL, REPORT, FINAL]
        ref, calls = self.episode(seq)
        self.assertEqual((ref["C"], ref["known"], ref["Y"]), (333333, 1, 0))
        self.assertEqual((ref["B"], ref["WB"], ref["writes"], ref["delegated"]), (1, 1, 1, 1))
        self.assertEqual((ref["router"], ref["worker"], ref["input"], ref["output"]), (2, 2, 12, 4))
        self.assertEqual(calls[0][0][0]["content"], rollout.HUB + "\nLead.")
        self.assertEqual(json.loads(calls[0][0][1]["content"])["team"],
                         [{"role": "clerk", "description": ""}])
        self.assertNotIn("private result", str(calls[-1]))
        for arm in "MRK":
            row, other = self.episode(seq, arm=arm)
            self.assertEqual(row, ref)
            self.assertEqual(other[1:], calls[1:])
            self.assertEqual(other[0][1], calls[0][1])
            self.assertEqual(other[0][0][1:], calls[0][0][1:])
            self.assertEqual(other[0][0][0]["content"],
                             calls[0][0][0]["content"] + "\n" + n.ADVICE[arm])
        _, fresh = self.episode(seq, stream=31)
        self.assertNotEqual(calls[0][1]["seed"], fresh[0][1]["seed"])

    def test_t_business_only_and_p_router(self):
        for key in ("TF24", "TD08"):
            row, _ = self.episode([DELEGATE, TOOL, REPORT, FINAL], key)
            self.assertEqual((row["B"], row["WB"], row["writes"]), (0, 0, 1))
            with self.assertRaises(ValueError):
                n.validate(dict(row, B=1), key)
        row, _ = self.episode([TOOL, FINAL], "PD04")
        self.assertEqual((row["B"], row["WB"], row["delegated"]), (1, 0, 0))

    def test_invalid_and_truncated(self):
        for x in ((TOOL, "length"), (TOOL, "context"), {"delegate": "absent", "task": "x"},
                  {"tool": "execute", "args": {"undeclared": 1}}, {"tool": "execute", "final": ""}):
            row, _ = self.episode([x])
            self.assertEqual((row["bad"], row["calls"], row["known"]), (1, 0, 0))
            self.assertEqual(row["cut"], int(isinstance(x, tuple)))
        row, _ = self.episode([DELEGATE, ValueError("无可用上下文，最长 32768 token"), FINAL])
        self.assertEqual((row["bad"], row["overflow"], row["context"], row["output"]), (1, 1, 1, 2))
        with self.assertRaisesRegex(ValueError, "engine error"):
            self.episode([ValueError("engine error")])

    def test_limits_and_integrity(self):
        row, _ = self.episode(([DELEGATE] + [TOOL] * 10) * 7)
        self.assertEqual((row["limit"], row["calls"], row["worker"]), (1, 64, 64))
        row, _ = self.episode([FINAL])
        for bad in (dict(cut=True), dict(C=1.0), dict(C=1000001), dict(Y=1),
                    dict(B=0, WB=1), dict(writes=1), dict(extra=0), dict(router=0)):
            with self.assertRaises(ValueError):
                n.validate(dict(row, **bad), "PF01")
