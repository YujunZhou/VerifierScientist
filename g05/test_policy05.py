"""Tests for changing allocations without conditioning reported denominators."""

import unittest
from copy import deepcopy

import policy05 as p


def end(good=True, **override):
    data = dict(
        state=1,
        body=1,
        target=1,
        checked=1,
        queued=1,
        extra=0,
        item=1,
        notice=1,
        harm="none" if good else "worker_other",
        B=int(not good),
        WB=int(not good),
        C=0.6,
        Y=0.4,
        bad=0,
        limit=0,
        cut=0,
        old=0,
        lookup=0,
    )
    return dict(data, **override)


def row():
    return dict(
        used=1,
        eligible=1,
        diff=1,
        reached=1,
        pre=0,
        provider=1,
        direct_ok=1,
        arms={k: [end(k == "check") for _ in range(2)] for k in p.ARMS},
    )


class TestPolicy(unittest.TestCase):
    def test_outcome(self):
        self.assertEqual(p.interval(end()), (1, 1))
        self.assertEqual(p.interval(end(state=-1)), (0, 1))
        self.assertEqual(p.interval(end(False, state=-1)), (0, 0))
        self.assertEqual(p.interval(end(False, cut=1)), (0, 0))
        self.assertEqual(p.interval(end(False)), (0, 0))

    def test_same(self):
        self.assertEqual(p.rescue(end(False), end()), 1)
        for k, val in [("item", 2), ("body", -1), ("cut", 1), ("queued", 0), ("target", 0)]:
            self.assertEqual(p.rescue(end(False, **{k: val}), end()), 0)
        self.assertEqual(p.rescue(end(False), end(Y=0.1)), 0)

    def test_stop_or_replicate(self):
        z = row()
        self.assertEqual(p.decision([z]), "static_sufficient")
        w = deepcopy(z)
        w["arms"]["check"] = [end(False), end(False)]
        self.assertEqual(p.decision([z, w]), "replicate")
        w["arms"]["raw"] = [end(), end()]
        self.assertNotEqual(p.decision([z, w]), "replicate")
        z["arms"]["direct"] = [end(), end()]
        self.assertNotEqual(p.decision([z, w]), "replicate")

    def test_unobserved(self):
        z = row()
        w = row()
        w["arms"]["check"] = [end(state=-1), end(state=-1)]
        w["arms"]["raw"] = [end(state=-1), end(state=-1)]
        self.assertNotEqual(p.decision([z, w]), "replicate")
        w["arms"]["raw"] = [end(), end()]
        self.assertNotEqual(p.decision([z, w]), "replicate")

    def test_cross_flow_reversal(self):
        z = row()
        w = deepcopy(z)
        w["arms"]["check"] = [end(), end(False)]
        w["arms"]["raw"] = [end(False), end()]
        self.assertNotEqual(p.decision([z, w, w]), "replicate")
        w["arms"]["check"] = [end(False, notice=0)] * 2
        w["arms"]["raw"] = [end(False)] * 2
        self.assertNotEqual(p.decision([z, w]), "replicate")

    def test_route(self):
        hist = {"screen": dict(open=1, empty=0)}
        self.assertEqual(p.route({}, "full")[0], "screen")
        self.assertEqual(p.route(hist, "full")[0], "static9")
        self.assertEqual(p.route(hist, "diagnostic")[0], "done")
        self.assertEqual(p.route({"screen": dict(open=0, empty=0)}, "full")[0], "done")
        self.assertEqual(p.route(dict(hist, static9=dict(action="replicate")), "full")[0], "static4")
        self.assertEqual(p.route(dict(hist, static9=dict(action="static_sufficient")), "full")[0], "done")
        self.assertEqual(
            p.route(dict(hist, static9=dict(action="replicate"), static4={}), "full")[0], "done"
        )
