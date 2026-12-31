"""Deterministic synthetic outputs. No real task records or model weights."""

import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

from g07.test_dispatch import fake_row
from parallel7 import native

from . import design as d


class Engine:
    def __init__(self, text):
        self.text = text
        self.seeds = []

    def generate(self, messages, **kwargs):
        self.seeds.append(kwargs["seed"])
        return {
            "text": self.text,
            "finish_reason": "eos",
            "prompt_ids": [1],
            "generated_ids": [2],
        }


def mock_cell(models, k, feed):
    mode, _p, _f, c, _j, t, h = k
    if mode == "proposal":
        text = (
            "Complete the requested task with "
            + ("careful " * (1 + c * 5 + d.METHODS.index(h)))
            + "review."
        )
        return d.execute(SimpleNamespace(large=Engine(text)), k, feed)
    if mode == "native":
        row = dict.fromkeys(native.COLUMNS, 0)
        row.update(
            router=2,
            worker=3,
            input=100,
            output=10,
            delegated=1,
            calls=1,
            writes=1,
            known=1,
            C=100000 + 100000 * ((t + int(h == "J")) % 2),
        )
        return row
    return fake_row(k[2:])


def simulate(stop="native24", invalid=False):
    rows = {}
    history = []
    for s in d.STAGES:
        keys = d.plan(s, rows)
        if keys:
            feed = d.feedback(s, rows)
            history.append(
                {
                    "stage": s,
                    "n": len(keys),
                    "seconds": 1,
                    "owners": [0],
                    "counts": {"0": len(keys)},
                }
            )
            for k in keys:
                if k in rows:
                    raise AssertionError("duplicate")
                if invalid and k[0] == "proposal":
                    row = d.execute(SimpleNamespace(large=Engine("")), k, feed)
                else:
                    row = mock_cell(None, k, feed)
                d.validate_row(k, row)
                rows[k] = row
        if s == stop:
            break
    return history, rows


class Design(unittest.TestCase):
    def test_range(self):
        hist, rows = simulate()
        self.assertEqual([a["stage"] for a in hist], list(d.STAGES))
        self.assertEqual(len(rows), 71898)
        self.assertEqual(len({k[2] for k in rows if k[0] == "native"}), 40)
        self.assertEqual(len(set().union(*(set(d.abc(i)[2]) for i in range(3)))), 12)

    def test_invalid(self):
        hist, rows = simulate("repeat", True)
        self.assertEqual([a["stage"] for a in hist], list(d.STAGES[:4]))
        for f in d.FAMILIES:
            self.assertEqual(
                set(d.variants("target", "94", f, rows).values()), {("base", "M")}
            )

    def test_evidence(self):
        _, rows = simulate("challenge")
        key = d.label("94", 0, 0)
        data = d.feedback("revise", rows)[key]
        real, sham = data["real"], data["sham"]
        self.assertEqual(len(real), 32)
        self.assertEqual(real[:16], sham[:16])
        self.assertNotEqual(real, sham)
        for i in range(16, 32, 4):
            for h in ("candidate", "default"):
                self.assertEqual(
                    Counter(tuple(v[h]) for v in real[i : i + 4]),
                    Counter(tuple(v[h]) for v in sham[i : i + 4]),
                )
        allowed = set(d.abc(0)[0] + d.abc(0)[1])
        for k in rows:
            if k[0] != "proposal" and k[2] not in allowed:
                rows[k]["S"] = 8000
        self.assertEqual(d.feedback("revise", rows)[key], data)
        e = Engine("Act carefully.")
        for h in d.METHODS[2:]:
            d.execute(SimpleNamespace(large=e), d.rule("94", 0, 0, h), {key: data})
        self.assertEqual(len(set(e.seeds)), 1)

    def test_alias(self):
        _, rows = simulate("revise")
        f = d.abc(0)[2][0]
        rows[d.rule("94", 0, 1, "rev")] = rows[d.rule("94", 0, 0, "draft")]
        self.assertEqual(
            d.variants("target", "94", f, rows)["1rev"], ("target", "0draft")
        )
        with patch.object(d.tasks, "controlled", return_value=None) as run:
            d.execute(
                SimpleNamespace(select=lambda p: None),
                ("target", "94", f, 0, 1, 3, "0draft"),
                d.feedback("test", rows),
            )
            self.assertEqual(run.call_args.args[1], "base")
            self.assertTrue(
                run.call_args.args[-1].endswith(
                    rows[d.rule("94", 0, 0, "draft")]["text"]
                )
            )

    def test_skip(self):
        _, rows = simulate("challenge")
        for k, r in rows.items():
            if k[0] == "native":
                r.update(C=0, writes=0)
            if k[0] == "base":
                r.update(S=0, manual=0)
        for stage in ("visibility", "transfer", "native16", "native24"):
            self.assertEqual(d.plan(stage, rows), [])
