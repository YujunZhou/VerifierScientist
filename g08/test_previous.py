"""Synthetic records only. No model, native loader, labels or old results."""

import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
from unittest.mock import patch

from g07.episode import COLUMNS
from parallel7 import design as d
from parallel7 import fleet as q
from parallel7 import native, report, scientist

from . import previous as p


def synthetic(key):
    mode, pair, f, c, j, t, h = key
    if mode == "science":
        r = dict.fromkeys(scientist.COLUMNS, 0)
        r.update(router=24, input=24, output=24, draft=1, tested=16)
        for name in scientist.LIMITS:
            r[name + "_input"] = r[name + "_output"] = 4 if name == "direct" else 5
        for name in scientist.LEARNED:
            r[name + "_ok"] = 4
            if name != "direct":
                r[name + "_rule"] = 1
        return r
    if mode == "native":
        return dict(
            dict.fromkeys(native.COLUMNS, 0),
            router=2,
            worker=1,
            delegated=1,
            calls=1,
            writes=1,
            input=300,
            output=30,
            C=int((h == "R") == (t % 2 == 0)),
        )
    r = dict.fromkeys(COLUMNS, 0)
    r.update(router=2, input=100, output=10)
    # 328 delegated D positions and two limited positions across 44/94.
    if h == "D" and (f == "D06" or (f == "F06" and (c or j))):
        return r
    automatic = int(pair in ("44", "94") and h == "D" and c == 0 and j == 1)
    manual = 0 if c or automatic else 2
    success = int(c or j or (h == "R") == (t % 2 == 0))
    risk = int(h == "K" and c and not j)
    r.update(
        worker=4,
        delegated=1,
        D=success,
        S=success * (1 - risk),
        H=risk,
        checked=int(not c),
        auto=automatic,
        manual=manual,
        calls=3,
        writes=success + automatic + manual,
        limit=int((f, c, j, t, h) == ("F01", 0, 0, 0, "D")),
    )
    return r


def fixture(root):
    meta = q.start(root, False, 10, p.SOURCE)
    start = time()
    q.put(root / "start", start)
    q.put(root / "started/0", [meta["job"], 0, start])
    q.put(root / "ready/0", 1)
    rows = {}
    history = []
    for i, stage in enumerate(d.STAGES):
        folder = root / str(i)
        spec = q.read(folder / "plan")
        q.put(folder / "opened", start)
        q.put(folder / "advance", 0)
        q.put(folder / "seconds", 1)
        n = len(rows)
        for j, group in enumerate(spec["groups"]):
            block = [synthetic(k) for k in group]
            rows.update(zip(map(tuple, group), block, strict=True))
            # No fsync for the thousands of disposable test files.
            for tag, value in (("claim", 0), ("done", [spec["stamp"], j, 0, block])):
                (folder / tag / str(j)).write_text(q.text([q.digest(value), value]))
        history.append(
            {"stage": stage, "n": len(rows) - n, "seconds": 1, "owners": [0]}
        )
        q.put(folder / "snapshot", [history, list(rows.items())])
        q.advance(root, meta, history, rows)
    receipt = {
        "job": meta["job"],
        "node": 0,
        "start": start,
        "end": start + 120,
        "seconds": 120,
        "status": "ok",
        "phase": "exit",
        "n": len(rows),
    }
    q.put(root / "closed/0", receipt)
    text = report.render(meta, history, rows, {0: receipt}, "closed", "exhausted", 120)
    (root / "P7_REPORT.txt").write_text(text)
    return meta, rows, history, receipt


class Previous(unittest.TestCase):
    def test_no_input_or_overlap(self):
        self.assertEqual(p.previous({}), "PREV_SKIP absent")
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "p7-private"
            root.mkdir()
            self.assertEqual(p.previous({"P7_OUT": root}), "PREV_SKIP metadata")
            for env in ({"P7_CODE": root.parent}, {"G08_OUT": root / "new"}):
                self.assertEqual(
                    p.previous(dict(P7_OUT=root, **env)), "PREV_SKIP paths"
                )
            alias = root.parent / "p7-symlink"
            alias.symlink_to(root)
            self.assertEqual(p.previous({"P7_OUT": alias}), "PREV_SKIP paths")

    def test_ambiguous_record(self):
        with TemporaryDirectory() as tmp:
            record = p.Archive(tmp).resolve() / "record"
            raw = '["' + q.digest({"x": 1}) + '",{"x":0,"x":1}]'
            record.write_text(raw)
            with self.assertRaisesRegex(ValueError, "encoding"):
                q.read(record)

    def test_versions_are_pinned(self):
        self.assertEqual(p.compare(None, p.REPORTED), ["CODE absent diff_unknown"])
        self.assertEqual(p.compare(q.ROOT, p.LOCAL[:16]), ["CODE checked 0"])
        with self.assertRaises(ValueError):
            p.compare(q.ROOT, p.REPORTED)
        with (
            patch.dict("os.environ", {"P7_VERSION": "unknown"}),
            self.assertRaises(ValueError),
        ):
            p.manifest(q.ROOT, "unknown")

    def test_oracle_pools_all_families_and_separates_states(self):
        rows = {}
        for group in ("pilot", "panel", "fresh"):
            for k in d.base.keys(group):
                f, c, j, _t, h = k
                r = synthetic(("base", "94", *k))
                if c:
                    r["S"] = int(h == ("M" if j else "R") or (h == "D" and f == "F01"))
                rows["base", "94", *k] = r
        lines = list(p.analysis(rows))
        self.assertIn("CELL 0 00 R 48 24 0 24 48 0 24 96 0", lines)
        self.assertIn("PAIR 0 10 K-M 48 0 0 0", lines)
        self.assertIn("PAIR 1 11 K-M 48 0 48 -48", lines)
        self.assertIn("PAIR 1 10 K-D 48 0 4 -4", lines)
        self.assertIn("BEST 0 DR 192 124 72 -52 R R R D", lines)
        self.assertIn("BEST 1 DMR 192 168 72 -96 MR MR R M", lines)

    def test_complete_and_damaged(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(native, "prepare", side_effect=AssertionError),
        ):
            root = Path(tmp).resolve() / "p7-private"
            meta, rows, history, receipt = fixture(root)
            self.assertEqual(len(rows), 28698)
            env = {"P7_OUT": root}
            before = {f: f.stat().st_mtime_ns for f in root.rglob("*")}
            result = p.previous(env)
            self.assertTrue(
                result.startswith("PREV_BEGIN fb81e283e3fc82bb local_manifest"),
                result[:120],
            )
            body, end = result.split("PREV_END ")
            self.assertEqual(end, sha256(body.encode()).hexdigest())
            self.assertEqual(body.count("\nCOST "), 11)
            self.assertIn("NODE 10 1 1 1 1 120 267", body)
            self.assertIn("REPORT matched", body)
            self.assertEqual(body.count("\nCELL "), 32)
            self.assertNotIn(str(root), result)
            self.assertNotIn(q.read(root / "config")["job"], result)
            self.assertEqual(before, {f: f.stat().st_mtime_ns for f in root.rglob("*")})

            # An internally checksummed report from the other revision is
            # still the wrong report for this batch.
            path = root / "P7_REPORT.txt"
            report_body = path.read_text().split("P7_END ")[0]
            foreign = report_body.replace(p.LOCAL[:16], p.REPORTED, 1)
            path.write_text(
                foreign + "P7_END " + sha256(foreign.encode()).hexdigest() + "\n"
            )
            with self.assertRaisesRegex(ValueError, "report content"):
                p.costs(p.Archive(root), meta, {0: receipt}, 120, history, rows)

            damaged = root / "0/done/0"
            damaged.unlink()
            self.assertEqual(p.previous(env), "PREV_SKIP seal")
            damaged.symlink_to(root / "1/done/0")
            self.assertEqual(p.previous(env), "PREV_SKIP seal")
            closed = root / "closed/0"
            receipt = q.read(closed)
            closed.unlink()
            q.put(closed, dict(receipt, job="f" * 32))
            self.assertEqual(p.previous(env), "PREV_SKIP receipts")
            meta = q.read(root / "config")
            (root / "config").unlink()
            q.put(root / "config", dict(meta, version="f" * 16))
            self.assertEqual(p.previous(env), "PREV_SKIP metadata")
