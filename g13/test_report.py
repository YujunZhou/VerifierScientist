"""纯合成报表检验。用替身提供折和母题，禁止读取任务或标签。"""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from g13 import report


class Synthetic:
    SIZES = ("4", "9")
    BASE = ("base", "grpo", "g2po", "ocsd", "procredit")
    CANDIDATES = ("contrast", "preserve", "disagree", "minimal", "transfer")
    METHODS = BASE + CANDIDATES
    STREAMS = (0, 1)
    p = SimpleNamespace(SOURCES=("S", "W", "R", "U", "PF", "PD", "TF", "TD"), CASES={})

    @classmethod
    def test_keys(cls, fold):
        keys = []
        for source in cls.p.SOURCES:
            for n in range(3):
                key = f"private-{source}-{fold}-{n}"
                cls.p.CASES[key] = dict(src=source, family=f"private-{source}-{fold}-{n > 0}")
                keys.append(key)
        return keys

    @classmethod
    def src(cls, k):
        return cls.p.CASES[k]["src"]

    @staticmethod
    def name(size, fold, method):
        return f"{size}-{fold}-{method}"

    @classmethod
    def jobs(cls):
        return [
            dict(id=cls.name(s, f, m), size=s, fold=f, method=m, needs=[])
            for f in range(4)
            for s in cls.SIZES
            for m in cls.METHODS
        ]


def receipt(method, pattern=(1, 1, 1)):
    rows = [
        [i, 1 - i, 1 - i, 1 - i, float(i)]
        for _ in Synthetic.p.SOURCES
        for i in pattern
        for _ in Synthetic.STREAMS
    ]
    views = {"main": rows}
    if method == "base":
        views.update(
            dict.fromkeys(
                ("review", "draft", "revised_minimal", "rewrite", "five", "mismatch"), rows
            )
        )
    elif method in Synthetic.CANDIDATES:
        views.update(dict.fromkeys(("bare", "draft", "revised", "x", "pick"), rows))
    return dict(
        views=views,
        controls={s: [1, 2, 1, 1, 1, 1, 1, 0, 1, 0] for s in Synthetic.p.SOURCES},
        rules={s: [1, 1, 0, 1, 2] for s in Synthetic.p.SOURCES},
        cost=dict(
            seconds=10.5,
            calls=120,
            prompt=250,
            generated=23,
            cut=5,
            private_note=123123123,
            g2po_states=77,
        ),
        private_note="must-never-leak",
    )


def matching(text, prefix):
    return [line for line in text.splitlines() if line.startswith(prefix)]


class Report(unittest.TestCase):
    def setUp(self):
        mock = patch.object(report, "_plan", return_value=Synthetic)
        mock.start()
        self.addCleanup(mock.stop)
        self.meta = dict(
            version="abcd1234" * 2, batch="abcdef98" * 4, n=23, private_note="must-never-leak"
        )
        self.jobs = Synthetic.jobs()

    def render(self, results, state="running"):
        return report.render(self.meta, self.jobs, results, state)

    def test_family_equal_and_pair_intersection(self):
        text = self.render(
            {
                "4-0-grpo": receipt("grpo", (0, 1, 1)),
                "4-0-contrast": receipt("contrast", (1, 0, 0)),
                "4-1-contrast": receipt("contrast"),
            }
        )
        self.assertEqual(
            matching(text, "M 4 PF contrast "),
            ["M 4 PF contrast 01 4 6 750 250 250 250 - - 750 0 2 500 500 1 0 1"],
        )
        self.assertEqual(
            matching(text, "M 4 S contrast "),
            ["M 4 S contrast 01 4 6 750 250 - - 250 250 750 0 2 500 500 1 0 1"],
        )
        self.assertEqual(
            matching(text, "M 4 TD contrast "),
            ["M 4 TD contrast 01 4 6 750 250 - - - - 750 0 2 500 500 1 0 1"],
        )
        aux = matching(text, "A 4 PF contrast ")[0]
        self.assertEqual(aux.count("750/250/250/250/750"), 5)
        self.assertTrue(aux.endswith(" 2 2 0 2 4"))
        self.assertIn("C 4 contrast 01 21 240 500 46 10", text)
        for marker in ("private", "123123123", "must-never-leak", "4-0-contrast"):
            self.assertNotIn(marker, text)

    def test_no_overlap_is_unknown(self):
        text = self.render(
            {"4-1-grpo": receipt("grpo"), "4-0-base": receipt("base"), "9-0-grpo": receipt("grpo")},
            "paused",
        )
        self.assertIn("state=paused", text)
        self.assertTrue(matching(text, "M 4 S base ")[0].endswith(" - 0 - - - - -"))
        self.assertIn("R 4 S base 0 1000/0/0/0/1000", text)

    def test_same_stream_matters(self):
        a, b = receipt("base"), receipt("grpo")
        for i, row in enumerate(a["views"]["main"]):
            row[0] = i % 2
            b["views"]["main"][i][0] = 1 - i % 2
        line = matching(self.render({"4-0-base": a, "4-0-grpo": b}), "M 4 PF base ")[0]
        self.assertTrue(line.endswith(" 0 2 500 500 0 2 0"))

    def test_headers_and_integrity(self):
        text = self.render({})
        self.assertIn("done=0/80", text)
        v = self.meta["version"]
        for data in (text, text.rstrip(), text.replace("\n", "\r\n")):
            self.assertEqual(report.check_text(data.encode(), v), text.splitlines()[0])
        for data in ("", text[:-10], text + "extra", text.replace("n=23", "n=24")):
            with self.assertRaises(ValueError):
                report.check_text(data.encode(), v)
        with self.assertRaises(ValueError):
            report.check_text(text.encode(), "0" * 16)

    def test_complete_size_and_all_methods(self):
        results = {j["id"]: receipt(j["method"]) for j in self.jobs}
        text = self.render(results, "final")
        self.assertLess(len(text), 39000)
        self.assertEqual(len(matching(text, "H ")), 16)
        self.assertEqual(
            [len(matching(text, prefix + " ")) for prefix in "MARC"], [160, 80, 16, 20]
        )
        self.assertIn("g2po_states=308", text)
        self.assertEqual(len(matching(text, "P ")), 80)
        self.assertEqual(
            matching(text, "P 9 PF contrast ")[0], "P 9 PF contrast" + " 0123/8/0/0/0/8/0" * 4
        )
        self.assertIn("done=80/80", report.check_text(text.encode(), self.meta["version"]))

    def test_reject_invalid(self):
        with self.assertRaises(ValueError):
            self.render({}, "final")
        with self.assertRaises(ValueError):
            self.render({"unlisted": receipt("base")})
        for bad in ([1, 0, 0, 0, float("nan")], [2, 0, 0, 0, 0], [0, 0]):
            r = receipt("grpo")
            r["views"]["main"][0] = bad
            with self.assertRaises(ValueError):
                self.render({"4-0-grpo": r})
        r = receipt("contrast")
        r["views"]["bare"].pop()
        with self.assertRaises(ValueError):
            self.render({"4-0-contrast": r})
        r = receipt("contrast")
        r["rules"]["S"][3:] = [2, 2]
        with self.assertRaises(ValueError):
            self.render({"4-0-contrast": r})


if __name__ == "__main__":
    unittest.main()
