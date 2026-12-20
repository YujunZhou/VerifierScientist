import unittest, tempfile
from pathlib import Path
from vs.dispatch import Queue
from vs.report import render, publish
from vs.runtime import read


class Reports(unittest.TestCase):
    def test_private(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            q = Queue(root)
            q.add(
                "finance.R.11.7",
                {"kind": "train", "domain": "finance", "private": "SECRET"},
            )
            q.run(
                lambda *a: dict(
                    groups=2, eval=dict(C=0.7, Y=None, tool="SECRET"), private="SECRET"
                )
            )
            q.add("target.one", {"kind": "eval", "split": "target"})
            q.add("target.two", {"kind": "eval", "split": "target"})
            q.run(lambda *a: dict(eval=dict(C=0.987654)), once=True)
            s = publish(q, "f" * 12, False)
            self.assertNotIn("SECRET", str(s))
            self.assertIn("eval.C", s["rows"]["finance.R.11.7"])
            self.assertNotIn("0.987654", str(s))
            self.assertEqual(
                render(s)["INDEX.md"], (root / "outbox/INDEX.md").read_text()
            )
            self.assertEqual(s, read(root / "outbox/summary.json"))
            self.assertFalse((root / "outbox/reports/target.one.md").exists())

    def test_independent(self):
        from vs.report import flatten

        self.assertEqual(flatten({"shared": 0})["shared"], 0)
        self.assertEqual(flatten({"shared": "R"})["shared"], 1)

    def test_holdout_never_releases_before_final_marker(self):
        with tempfile.TemporaryDirectory() as td:
            q = Queue(Path(td))
            q.add("holdout.finance", {"kind": "holdout"})
            q.run(lambda *a: dict(eval=dict(C=0.475)))
            self.assertEqual(
                publish(q, "0" * 12)["rows"]["holdout.finance"],
                dict(sealed=1, status="done"),
            )
            q.add("target.finance.original", {"kind": "eval"})
            q.run(lambda *a: dict(eval=dict(C=0.4)))
            self.assertNotIn(
                "eval.C", publish(q, "0" * 12)["rows"]["target.finance.original"]
            )
            q.add("release", {"kind": "release"})
            q.run(lambda *a: {})
            self.assertEqual(
                publish(q, "0" * 12)["rows"]["target.finance.original"]["eval.C"], 0.4
            )
