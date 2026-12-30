"""No real models or benchmark needed."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO
import json
import unittest

from g07.test_dispatch import Script, RET, END, GO, fake_row
from g07.world import examples
from .test_scientist import Script as Judge
from . import design as d, fleet as q, report, native, scientist, treat


def mock_cell(_models, k, feedback):
    mode, p, f, c, j, t, h = k
    if mode == "native":
        score = int((t % 2 == 0) == (h == "R"))
        return dict(
            dict.fromkeys(native.COLUMNS, 0),
            router=2,
            worker=3,
            delegated=1,
            input=100,
            output=10,
            calls=1,
            writes=1,
            known=1,
            C=score * 1000000,
            Y=score * 1000000,
        )
    if mode == "science":
        return scientist.run(Judge(), feedback[p], t)
    row = fake_row(k[2:])
    if not c and not j and t % 2:
        row["D"] = row["S"] = int(h == "D")
        row["manual"] = row["checked"] = 1
        row["writes"] = 2
    if h == "R" and not c and j:
        row["D"] = row["S"] = 0
    if mode == "base" and t == 0 and f == "F01":
        row["limit"] = 1
    return row


def synthetic(side):
    rows = {}
    hist = []
    for stage in d.STAGES:
        keys = d.plan(stage, rows, side)
        if not keys:
            continue
        feeds = {
            p: d.source(rows, p) for p in {k[1] for k in keys if k[0] == "science"}
        }
        for k in keys:
            v = mock_cell(None, k, feeds)
            d.validate_row(k, v)
            rows[k] = v
        hist.append(dict(stage=stage, n=len(keys), seconds=100, owners=[0]))
    return rows, hist


class Plan(unittest.TestCase):
    def test_all_waves(self):
        for side in (False, True):
            rows, hist = synthetic(side)
            self.assertEqual([h["stage"] for h in hist], list(d.STAGES))
            self.assertEqual(hist[0]["n"], 1024 if side else 1152)
            self.assertEqual(len(d.original(rows, "44")), 0 if side else 1536)
            text = report.render(
                dict(side=side, nodes=25),
                hist,
                rows,
                {0: dict(seconds=7200)},
                "closed",
                "exhausted",
                7200,
            )
            self.assertEqual(report.check(text), ("closed", len(rows)))
            with self.assertRaises(ValueError):
                report.check(text.replace("HA ", "HA  ", 1))
            self.assertLess(len(text), 25000)

    def test_original_and_placement(self):
        first = []
        for mode in (
            "base",
            "hidden",
            "word",
            "note",
            "long",
            "handoff",
            "indep",
            "scaffold",
        ):
            seq = (
                [GO]
                + [dict(tool=m, args=a) for _, m, a in examples("F01", 0, 1)["ok"]]
                + [RET, END]
            )
            b = Script(seq)
            r = treat.evaluate(b, (mode, "44", "F01", 0, 1, 0, "R"))
            self.assertTrue(r["S"] and r["auto"])
            first.append(b.prompts[0])
            if mode == "handoff":
                self.assertIn(
                    "Also verify", json.loads(b.prompts[1][0][-1]["content"])["task"]
                )
                self.assertNotIn("Also verify", b.prompts[0][0][0]["content"])
        self.assertEqual(first[0], first[4])
        self.assertNotIn("automatically", first[1][0][-1]["content"])
        self.assertNotEqual(first[0][1], first[6][1])
        with self.assertRaises(ValueError):
            treat.evaluate(Script([END]), ("handoff", "44", "F01", 0, 1, 0, "R"))

    def test_early_stop(self):
        rows = {k: mock_cell(None, k, {}) for k in d.plan("pilot", {})}
        for k in list(rows):
            if k[0] == "native":
                rows[k].update(Y=0, writes=0)
            else:
                rows[k] = fake_row(k[2:], "none" if k[1] == "44" else "ceiling")
        panel = d.plan("panel", rows)
        self.assertEqual(len(panel), 128)
        self.assertTrue(all(k[:2] == ("scaffold", "44") for k in panel))
        self.assertFalse(any(d.plan(s, rows) for s in d.STAGES[2:]))

    def test_concurrent(self):
        with (
            TemporaryDirectory() as tmp,
            redirect_stdout(StringIO()),
            patch.object(d, "STAGES", ("pilot",)),
        ):
            root = Path(tmp) / "run"
            meta = q.start(root, True, 4, "mock")
            q.put(root / "start", q.time())
            with ThreadPoolExecutor(4) as pool:
                counts = list(
                    pool.map(
                        lambda i: q.cycle(root, meta, i, None, mock_cell, 0.01),
                        range(4),
                    )
                )
            self.assertEqual(sum(counts), 1024)
            self.assertEqual(q.read(root / "end")["count"], 1)
            hist, rows, _ = q.materialize(root, meta, 1)
            self.assertEqual(len(rows), 1024)
            self.assertEqual(Counter(k[0] for k in rows), {"base": 384, "native": 640})
            bad = root / "0/done/0"
            bad.write_text("[]")
            with self.assertRaises(ValueError):
                q.materialize(root, meta, 1)

    def test_watchdog(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            meta = q.start(root, False, 1, "test")
            q.put(root / "start", q.time() - 40000)
            self.assertEqual(q.cycle(root, meta, 0, None, mock_cell, 0.01), 0)
            self.assertTrue((root / "halt").exists())
            self.assertEqual(list((root / "0/claim").iterdir()), [])

    def test_clock_limits_next_whole_round(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp) / "run"
            meta = q.start(root, False, 1, "mock")
            q.put(root / "start", q.time() - 36001)
            self.assertEqual(q.cycle(root, meta, 0, None, mock_cell, 0.01), 1152)
            end = q.read(root / "end")
            self.assertEqual(
                (end["count"], end["reason"], end["next"]), (1, "window", "panel")
            )
            self.assertFalse((root / "1").exists())

    def test_late_failure_preserves_only_sealed_wave(self):
        from .__main__ import dispatch, collect
        from contextlib import nullcontext

        with (
            TemporaryDirectory() as tmp,
            redirect_stdout(StringIO()),
            patch.object(native, "prepare", return_value="mock"),
        ):
            root = Path(tmp) / "run"
            q.start(root, False, 1, "mock")

            def fault(eng, k, feedback):
                if k[0] == "native" and k[5] >= 1:
                    raise ValueError("injected failure")
                return mock_cell(eng, k, feedback)

            with self.assertRaises(ValueError):
                dispatch(root, 0, nullcontext, fault)
            self.assertTrue((root / "halt").exists())
            with self.assertRaises(ValueError):
                collect(root)
            with self.assertRaises(ValueError):
                dispatch(root, 0, nullcontext, fault)
            collect(root, True)
            self.assertEqual(
                report.check((root / "P7_PARTIAL.txt").read_text()), ("partial", 1152)
            )
            self.assertFalse((root / "P7_REPORT.txt").exists())
