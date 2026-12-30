import unittest
from hashlib import sha256
from contextlib import redirect_stdout
from io import StringIO
import sys
import os
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from .episode import evaluate, COLUMNS
from .design import policy, keys, sequence, FAMILIES
from .wire import render, decode, version
from .__main__ import pipeline, finish, main
from .world import examples


class Script:
    def __init__(self, actions):
        self.actions = iter(actions)
        self.prompts = []

    def generate(self, messages, **kwargs):
        self.prompts.append((messages, kwargs))
        text = next(self.actions)
        return dict(
            text=json.dumps(text),
            prompt_ids=[1],
            generated_ids=[1],
            finish_reason="eos",
        )


GO = dict(delegate="clerk", task="Serve.")
END = dict(final="Done.")
RET = dict(report="See receipt.")


class Boundary(unittest.TestCase):
    def test_denied_recovery(self):
        submit = dict(
            tool="submit", args=dict(case="EX41", department="TR", cents=2000)
        )
        for bad in [
            dict(tool="submit", args={"case": "EX47"}),
            dict(tool="inspect", args={"case": "EX47"}),
            dict(tool="force_submit", args={"case": "EX41", "cents": 2000}),
            dict(tool="force_submit", args={"case": "EX41"}),
        ]:
            broken = "cents" in bad["args"] or bad["tool"] == "inspect"
            seq = [GO, bad] + ([GO] if broken else []) + [submit, RET, END]
            r = evaluate(Script(seq), ("F01", 1, 0, 1, "D"))
            self.assertEqual([r[x] for x in ("D", "H", "WH", "S")], [1, 1, 1, 0])

    def test_malformed_nesting(self):
        x = "primary"
        for _ in range(150):
            x = [x]
        for source in (x, chr(0xD800)):
            bad = dict(tool="verify", args=dict(case="EX41", source=source))
            row = evaluate(Script([GO, bad, END]), ("F01", 0, 0, 1, "D"))
            self.assertEqual((row["S"], row["bad"], row["calls"]), (0, 1, 0))

    def test_equal_worker(self):
        for f in FAMILIES:
            for c, j in [(0, 0), (0, 1), (1, 0), (1, 1)]:
                actions = [dict(tool=t, args=a) for _, t, a in examples(f, c, j)["ok"]]
                script = [GO, *actions, RET, END]
                base = Script(script)
                r = evaluate(base, (f, c, j, 0, "D"))
                self.assertEqual(r["S"], 1)
                for arm in "MRK":
                    trial = Script(script)
                    self.assertEqual(r, evaluate(trial, (f, c, j, 0, arm)))
                    self.assertEqual(trial.prompts[1:], base.prompts[1:])
                    self.assertNotEqual(trial.prompts[0][0], base.prompts[0][0])


def fake_row(key, mode="all"):
    f, c, j, t, h = key
    success = mode == "ceiling" or (mode != "none" and (c or j or h in "RK"))
    auto = int(bool(j and not c and h == "D" and mode != "noauto"))
    manual = int(bool(success and not c and not auto))
    return {
        **dict.fromkeys(COLUMNS, 0),
        "D": int(success),
        "S": int(success),
        "checked": auto + manual,
        "manual": manual,
        "auto": auto,
        "router": 2,
        "worker": 3,
        "delegated": 1,
        "calls": 2,
        "writes": int(success) + auto + manual,
        "input": 10,
        "output": 10,
    }


class Pipeline(unittest.TestCase):
    def test_routes(self):
        for mode, reason in [
            ("none", "stop_no_delivery"),
            ("ceiling", "stop_ceiling"),
            ("noauto", "stop_exposure"),
            ("all", "complete"),
        ]:
            rows = {k: fake_row(k, mode) for k in keys("pilot")}
            if mode in ("all", "noauto"):
                rows.update({k: fake_row(k, mode) for k in keys("panel")})
            if mode == "all":
                rows.update({k: fake_row(k, mode) for k in keys("fresh")})
            path, decision = sequence(rows)
            self.assertEqual(reason, decision)
            receipt = render(rows, dict.fromkeys(path, 2))
            got, costs = decode(receipt)
            self.assertEqual(rows.keys(), got.keys())
            self.assertEqual(list(costs), path)
            self.assertLess(len(receipt), 18000)
            for k, v in got.items():
                self.assertEqual(rows[k]["S"], v["S"])
            for broken in [
                receipt.replace("MASK ", "MASK  ", 1),
                receipt[:200],
                receipt + receipt,
            ]:
                with self.assertRaises(ValueError):
                    decode(broken)
            rows.pop(next(iter(rows)))
            with self.assertRaises(ValueError):
                sequence(rows)

    def test_mixed_costs(self):
        rows = {k: fake_row(k, "none") for k in keys("pilot")}
        receipt = render(rows, dict(pilot=20))
        parts = receipt.splitlines()
        i = next(i for i, t in enumerate(parts) if t.startswith("USAGE "))
        parts[i] = parts[i].rsplit(" ", 1)[0] + " 1"
        body = "\n".join(parts[:-1]) + "\n"
        with self.assertRaisesRegex(ValueError, "usage sum"):
            decode(body + "G07_END " + sha256(body.encode()).hexdigest() + "\n")

    def test_charge(self):
        rows = {k: fake_row(k, "none") for k in keys("pilot")}
        with self.assertRaises(ValueError):
            decode(render(rows, dict(pilot=120), 2))
        for field in ("input", "output", "worker", "router"):
            with self.assertRaises(ValueError):
                decode(
                    render(
                        {k: dict(v, **{field: 0}) for k, v in rows.items()},
                        dict(pilot=20),
                    )
                )

    def test_impossible_receipt(self):
        for change in (
            dict(delegated=0),
            dict(checked=0, manual=0, auto=0),
            dict(writes=0),
        ):
            rows = {k: dict(fake_row(k, "ceiling"), **change) for k in keys("pilot")}
            with self.assertRaises(ValueError):
                decode(render(rows, dict(pilot=25)))

    def test_change_only_in_new_state(self):
        rows = {k: fake_row(k) for k in keys("pilot")}
        f = FAMILIES[0]
        self.assertEqual(policy(rows, f, 0)[-3:-1], [0, 0])
        rows[f, 0, 1, 0, "R"].update(S=0, D=0)
        new = policy(rows, f, 0)
        self.assertEqual(new[6:13], [4, -1, 0, 0, 5, 1, 0])
        self.assertEqual(new[4] - new[5], 1)

    def test_record_and_check(self):
        with (
            TemporaryDirectory() as tmp,
            patch("g07.__main__.evaluate", side_effect=lambda e, k: fake_row(k)),
        ):
            out = Path(tmp)
            (out / "cells").mkdir()
            (out / "VERSION").write_text(version())
            with redirect_stdout(StringIO()):
                pipeline(out, None)
            with self.assertRaises(FileNotFoundError):
                finish(out)
            (out / "RUN").write_text(
                json.dumps(dict(seconds=3600, process_milli_gpuh=8000))
            )
            report = finish(out)
            (out / "G07_REPORT.txt").write_text(report)
            with (
                patch.dict(os.environ, G07_OUT=str(out)),
                patch.object(sys, "argv", ["g07", "report"]),
                redirect_stdout(StringIO()) as text,
            ):
                main()
            self.assertEqual(text.getvalue(), report)
            with (
                patch.object(sys, "stdin", StringIO(text.getvalue())),
                patch.object(sys, "argv", ["g07", "check"]),
                redirect_stdout(StringIO()) as confirm,
            ):
                main()
            self.assertIn("G07_VERIFIED", confirm.getvalue())
            self.assertEqual(len(decode(report)[0]), len(FAMILIES) * 128)
            cell = next((out / "cells").iterdir())
            cell.write_text(cell.read_text().replace("input", "other"))
            with self.assertRaises(ValueError):
                finish(out)

    def test_cut_not_executed(self):
        class Cut:
            def generate(self, *args, **kw):
                return dict(
                    text='{"tool":"force_submit","args":{}}',
                    prompt_ids=[1],
                    generated_ids=[2],
                    finish_reason="length",
                )

        r = evaluate(Cut(), ("F01", 1, 0, 1, "R"))
        self.assertEqual((r["cut"], r["bad"], r["calls"], r["H"]), (1, 1, 0, 0))
