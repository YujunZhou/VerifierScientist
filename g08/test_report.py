import unittest

from . import fleet, report
from .test_design import simulate


def build(stop="native24", invalid=False, partial=False):
    hist, rows = simulate(stop, invalid)
    status, reason = ("partial", "technical") if partial else ("closed", "exhausted")
    return report.render(
        {"version": fleet.version(), "nodes": 25},
        hist,
        rows,
        {0: {"status": "ok", "seconds": 52000}},
        status,
        reason,
        52000,
    )


class Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = build()

    def test_accounting(self):
        self.assertEqual(report.check(self.data), ("closed", 71898))
        brief = report.brief(self.data)
        self.assertLess(len(brief), 12000)
        for v in (self.data, brief):
            self.assertNotIn("requested task", v)
            self.assertNotIn("PF01", v)
            self.assertIn("52000 416000", v)
        self.assertIn("NAT 94 TF 24 J 576 576 150 0 -1 -1", self.data)
        self.assertIn("SCI target 94 0 direct 576 576", self.data)
        self.assertIn("C 94 0 K 192 192 0", brief)
        self.assertIn("P base 94 0 01 KC", brief)
        self.assertIn("S target 94 0 rev 432 432 0 0 0", brief)
        self.assertIn("B 94 0 rev 01 144", brief)
        self.assertIn("N 94 TF J 150 0 -1 -1", brief)

    def test_partial(self):
        for stage in [
            "screen",
            "draft",
            "challenge",
            "revise",
            "test",
            "visibility",
            "native16",
        ]:
            self.assertEqual(report.check(build(stage, partial=True))[0], "partial")

    def test_invalid(self):
        data = build(invalid=True)
        report.check(data)
        self.assertIn("RULE 94 rev 9 0 0 0 0", data)
        self.assertIn("SCI target 94 4 rev 576 432", data)
        self.assertNotIn("COST test", data)

    def test_missing(self):
        hist, rows = simulate("screen")
        data = report.render(
            {"version": fleet.version(), "nodes": 25},
            hist,
            rows,
            {},
            "partial",
            "missing",
            -1,
            missing=(12, 2),
        )
        self.assertEqual(report.check(data), ("partial", 9984))
        self.assertIn("12 2 -1 -1", data)

    def test_damage(self):
        v = self.data.splitlines()[:-1]
        for modified in (
            self.data.replace("closed", "partial"),
            report.pack(v[:-1]),
            report.pack(v + [v[-1]]),
            report.pack([x for x in v if "BY target" not in x]),
            report.pack(
                [
                    x.replace(
                        "NAT 94 TF 24 J 576 576 150 0 -1 -1",
                        "NAT 94 TF 24 J 576 576 150 0 0 0",
                    )
                    for x in v
                ]
            ),
        ):
            with self.assertRaises(ValueError):
                report.check(modified)
