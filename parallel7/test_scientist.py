"""CPU isolation tests with synthetic counts and scripted completions only."""

import re
import unittest
from unittest.mock import patch

from parallel7 import scientist as s


def source():
    # Prefer R only with a matching file and automatic verification.
    return {k: int((k[1] == k[2] == 1) == (k[-1] == "R")) for k in s.EXPECTED}


class Script:
    def __init__(self, overrides=None):
        self.calls = []
        self.overrides = overrides or {}

    def generate(self, messages, **opts):
        prompt = messages[1]["content"]
        i = len(self.calls)
        self.calls.append((prompt, opts))
        if i in (0, 5, 6, 7):
            text = "Use R if public facts favor it, otherwise D."
        else:
            text = "".join(
                "R" if state == "file=same auto=yes" else "D"
                for state in prompt.splitlines()[-4:]
            )
        text, why = self.overrides.get(i, (text, "eos"))
        return dict(text=text, finish_reason=why, prompt_ids=[0, 1], generated_ids=[0])


class ScientistTest(unittest.TestCase):
    def test_paired_forecasts_and_budget(self):
        seen = set()
        for stream in range(16):
            engine = Script()
            row = s.run(engine, source(), stream)
            s.validate(row)
            self.assertEqual(row["router"], len(engine.calls))
            self.assertEqual(24, len(engine.calls))
            self.assertEqual(1568, sum(o["max_new_tokens"] for _, o in engine.calls))
            self.assertEqual(48, row["input"])
            self.assertEqual(24, row["output"])
            self.assertEqual((0, 16, 0), (row["bad"], row["tested"], row["counter"]))
            self.assertEqual(row["freq"], 0)
            for m in s.LEARNED + ("table",):
                self.assertEqual(row[m], 0x8888)
            for m in s.LEARNED:
                self.assertEqual(row[m + "_ok"], 4)
            seeds = [opts["seed"] for prompt, opts in engine.calls]
            self.assertFalse(seen.intersection(seeds))
            self.assertEqual(seeds[5], seeds[6])
            self.assertEqual(seeds[8:12] * 4, seeds[8:])
            seen.update(seeds)
        self.assertEqual(11 * 16, len(seen))

    def test_source_only_and_no_identifiers(self):
        engine = Script()
        row = s.run(engine, source(), 0)
        messages = [p for p, _ in engine.calls]
        self.assertTrue(all(type(x) is int for x in row.values()))
        self.assertNotRegex("\n".join(messages), r"\b[A-Z]{1,2}\d\d\b")
        for family in s.TARGET:
            task = s._features(family, 0, 0)[0]
            self.assertFalse(any(task in p for p in messages[:8]))
            self.assertEqual(sum(task in p for p in messages[8:]), 4)
        for family in s.CHECK:
            task = s._features(family, 0, 0)[0]
            self.assertNotIn(task, messages[0])
            self.assertIn(task, messages[5])
            self.assertIn(task, messages[6])
            self.assertIn(task, messages[7])
        # No feedback in challenge forecasts or transfer by frozen rules.
        for p in messages[1:5] + messages[8:20]:
            self.assertNotIn("D=", p)
            self.assertNotIn("R=", p)
        for p in messages[20:]:
            self.assertEqual(p.count("D="), 32)
            self.assertEqual(p.count("R="), 32)
            self.assertNotIn("Prior rule", p)
        # Changing middle outcomes cannot affect the first rule or the forecasts.
        alt = Script()
        s.run(alt, {k: v ^ int(k[0] in s.CHECK) for k, v in source().items()}, 0)
        self.assertEqual(engine.calls[:5], alt.calls[:5])
        self.assertNotEqual(engine.calls[5][0], alt.calls[5][0])

    def test_counterexamples_are_signed_and_exclude_ties(self):
        engine = Script()
        data = {k: 1 - v for k, v in source().items()}
        for key in data:
            if key[0] == s.CHECK[0]:
                data[key] = 1
        row = s.run(engine, data, 0)
        self.assertEqual(row["counter"], 12)
        rev, review = [p for p, _ in engine.calls[5:7]]
        self.assertEqual(len(re.findall(r"P=[DR] !", rev)), 12)
        self.assertNotIn("!", review)
        extract = r"file=\w+ auto=\w+ D=\d R=\d(?: P=[DR])?"
        self.assertEqual(re.findall(extract, rev), re.findall(extract, review))

    def test_source_shape_rejected_before_generation(self):
        data = source()
        k = next(iter(data))
        missing = data.copy()
        del missing[k]
        invalid = [
            missing, {**data, k: True}, {**data, k: 2}, {**data, k: "1"},
            {**data, (s.TARGET[0], 0, 0, 0, "D"): 1},
            {**data, (s.SOURCE[0], 0, 0, 0, "K"): 1},
            {**data, (s.SOURCE[0], 0, 0, 4, "R"): 1},
            {**missing, (k[0], bool(k[1]), *k[2:]): data[k]},
        ]
        for bad in invalid:
            with self.assertRaises(ValueError):
                s.run(None, bad, 0)
        for stream in (-1, 16, True, 1.0):
            with self.assertRaises(ValueError):
                s.run(None, data, stream)

    def test_public_goal_only(self):
        goals = {
            (f, *state): s.Session(f, *state).public["goal"]
            for f in s.FAMILIES for state in s.STATES
        }

        class PublicOnly:
            __slots__ = ("public",)

            def __init__(self, f, c, j):
                # Reverse the visible relationship only for test workflows.
                self.public = {"goal": goals[f, c ^ int(f in s.TARGET), j]}

            def close(self):
                pass

        with patch.object(s, "Session", PublicOnly):
            row = s.run(Script(), source(), 1)
            for m in s.LEARNED + ("table",):
                self.assertEqual(row[m], 0x2222)

    def test_bad_outputs_and_conservative_fallback(self):
        script = Script({
            1: ("RRRR", "context"),
            8: ("RDDD", "length"),
            13: ("RRDDD", "eos"),
            18: ("DDDD plus text", "eos"),
            23: ("D D D ?", "eos"),
        })
        row = s.run(script, source(), 1)
        self.assertEqual((5, 2, 12), (row["bad"], row["cut"], row["tested"]))
        for i, m in enumerate(s.LEARNED):
            self.assertEqual(row[m + "_ok"], 3)
            self.assertEqual(row[m], 0x8888 ^ (8 << (4 * i)))
        for i, groups in [(0, ("rev", "review")), (5, ("rev",)), (7, ("once",))]:
            engine = Script({i: ("<invalid D and R>", "eos")})
            row = s.run(engine, source(), 0)
            self.assertEqual(row["bad"], 1)
            self.assertEqual(len(engine.calls), 24)
            for m in groups:
                self.assertEqual(row[m + "_ok"], 0)
                self.assertEqual(row[m], 0)
            self.assertEqual(row["direct"], 0x8888)

    def test_validate(self):
        row = s.run(Script(), source(), 0)
        for k, v in [
            ("new", 1), ("input", 0), ("rev", True), ("table", 3), ("freq", 5),
            ("draft", 0), ("tested", 7), ("counter", 18), ("rev_ok", 3),
            ("router", 23), ("once", 65536), ("bad", 3), ("direct_ok", 5),
        ]:
            with self.subTest(field=k), self.assertRaises(ValueError):
                s.validate({**row, k: v})

    def test_all_truncated_and_tied(self):
        data = dict.fromkeys(s.EXPECTED, 1)
        scripted = Script({i: ("R R R R", "length") for i in range(s.CALLS)})
        row = s.run(scripted, data, 0)
        self.assertEqual(row["cut"], 24)
        self.assertEqual(row["bad"], 24)
        self.assertEqual(row["tested"], 0)
        self.assertTrue(all(row[m] == 0 for m in s.METHODS))
        with self.assertRaises(ValueError):
            s.validate({**row, "cut": 0, "bad": 0})


if __name__ == "__main__":
    unittest.main()
