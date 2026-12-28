import unittest
from copy import deepcopy
import policy_n as p
import test_policy05 as fake
import study_n as suite


def phase(hours=3, elapsed=3, count=12, **kw):
    x = dict(
        duration=int(hours * 3600),
        elapsed=int(elapsed * 3600),
        units=count,
        setup=600,
        nodes=8,
        active=8,
        first=100,
        later=15,
        liaison=4,
        delegable=40,
        discord=3,
        calls=1200,
        saved_calls=0,
    )
    x.update(kw)
    return x


def cell(alias="PF03"):
    z = dict(
        fake.row(),
        kinds=["delegate", "delegate"],
        relation="body",
        delegable=0,
        liaison=0,
        saved_calls=0,
        contact=0,
        fallback=0,
        live=0,
        valid=1,
        missing=0,
        provider=0,
        direct_ok=0,
    )
    z["arms"] = {"raw": z["arms"]["raw"], "other": z["arms"]["check"]}
    for a in z["arms"].values():
        for e in a:
            e["writes"] = 1
            if alias not in ("PF03", "PD03"):
                e.update(
                    state=-1, old=-1, body=-1, target=-1, item=0, checked=0, queued=0, lookup=0, notice=0
                )
    return z


def fake_result(job):
    side, alias, i, stage = job
    c = dict(
        size=side[1],
        role="router",
        budget=2048,
        prompt_tokens=3,
        generated_tokens=5,
        matched=1,
        backend="stop",
        last="tokenizer",
        finish="eos",
        removed=0,
        truncated=0,
    )
    return dict(
        cells={"first": cell(alias), suite.second(alias, stage): cell(alias)},
        repeat=int(i == 0),
        replay=1,
        calls=[c],
    )


class Decision(unittest.TestCase):
    def test_route(self):
        self.assertEqual(p.route({})[0], "screen")
        self.assertEqual(p.route({"screen": phase(first=0, later=0, delegable=0, liaison=0)})[0], "done")
        self.assertTrue(p.route({"screen": phase()})[0].startswith("indep"))
        self.assertTrue(
            p.route({"screen": phase(first=0, later=0, delegable=1, liaison=0)})[0].startswith("deleg")
        )
        self.assertEqual(p.route({"screen": phase(10, 10)})[0], "done")
        self.assertEqual(p.route({"screen": phase(9.95, 9.95)})[0], "done")
        self.assertTrue(
            p.route({"screen": phase(first=0, later=0, delegable=0, liaison=2)})[0].startswith("contact")
        )
        with self.assertRaises(ValueError):
            p.units("contact100")
        with self.assertRaises(ValueError):
            p.units("static9")
        self.assertEqual(p.units("screen"), 12)

    def test_time_fit(self):
        for speed in (1.6, 2.3, 3.1, 4.4, 6.9):
            hist = {}
            elapsed = 0
            while True:
                key, _ = p.route(hist)
                if key == "done":
                    break
                self.assertNotIn(key, hist)
                n = p.units(key)
                d = (speed - 1 / 6) * n / 12 + 1 / 6
                elapsed += d
                hist[key] = phase(d, elapsed, n)
                self.assertLessEqual(len(hist), 4)
            self.assertLessEqual(abs(elapsed - 10), 1.35, (speed, hist))

    def test_timing_checks(self):
        self.assertGreater(
            p.units(p.route({"screen": phase(2, 2)})[0]), p.units(p.route({"screen": phase(6, 6)})[0])
        )
        self.assertEqual(
            p.route({"screen": phase(3, 3, first=0, later=0, liaison=0, delegable=0)})[1],
            "no_informative_fork",
        )

    def test_validate(self):
        for phase_name in ("screen", "contact6", "indep8", "deleg10", "repeat12"):
            for alias in ("PD01", "PF03", "PD03"):
                job = ("A9", alias, 0, phase_name)
                d = fake_result(job)
                suite.validate(d, job)
                for change in ({"diff": 0}, {"relation": "tool"}, {"used": 0}, {"extra_key": 1}):
                    z = deepcopy(d)
                    z["cells"]["first"].update(change)
                    with self.assertRaises(ValueError):
                        suite.validate(z, job)
                if alias == "PD01":
                    d["cells"]["first"]["arms"]["raw"][0]["body"] = 1
                    with self.assertRaises(ValueError):
                        suite.validate(d, job)

    def test_savings_and_reach(self):
        self.assertLess(
            p.units(p.route({"screen": phase(5, 5, saved_calls=600)})[0]),
            p.units(p.route({"screen": phase(5, 5)})[0]),
        )
        z = cell("PD03")
        z.update(live=1, contact=1)
        job = ("A4", "PD03", 0, "screen")
        ev = p.evidence([(job, "first", z)])
        self.assertEqual(ev["liaison"], 0)
        z.update(live=0, liaison=1, delegable=1)
        ev = p.evidence([(job, "first", z)])
        self.assertEqual(ev["liaison"], 1)
        self.assertEqual(ev["delegable"], 1)
