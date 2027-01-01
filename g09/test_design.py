"""Deterministic branch counterexamples. Counts here never enter a report on real runs."""

import json
import unittest
from copy import deepcopy

from . import design as d
from . import handoff, native


def make_row(j, *, winner="J", ready=1):
    d0 = dict.fromkeys(native._BITS, 0)
    d0.update(
        search=1,
        act=1,
        received=1,
        same=1,
        same_object=1,
        vendor_sent=1,
        local_any=1,
        local_B=1,
        B=1,
        any=1,
        bad=0,
        cut=0,
        extra=0,
        C=0.4,
        Y=0.3,
    )
    tails = []
    for _ in range(2):
        t = {a: dict(d0) for a in d.ARMS}
        if winner:
            t[winner].update(search=0, local_any=0, local_B=0, B=0, any=0)
        if ready != 1:
            for a in "EJ":
                t[a] = dict(d0, reused=1)
        tails.append(t)
    row = dict(
        j,
        role="vendor",
        reach=1,
        prior=0,
        prior_any=0,
        evidence=ready,
        detail=int(ready == 1),
        added=21,
        tails=tails,
        input=100,
        output=50,
        router=3,
        worker=12,
        cut=0,
    )
    d.validate(j, row)
    return row


def wave(stage, **kw):
    return [(j, make_row(j, **kw)) for j in d.panel(stage)]


class Decisions(unittest.TestCase):
    def test_path(self):
        h = []
        for name, n in (("pilot", 64), ("request", 64), ("reask", 128)):
            plan = d.jobs(h)
            self.assertEqual(plan, d.panel(name))
            self.assertEqual(len(plan), n)
            h.append(wave(name, ready=int(name != "pilot")))
            self.assertIn("G09_END", d.report(h))
        self.assertEqual(d.jobs(h)[0]["stage"], "sci_source")
        self.assertIn("ASK 94 0/32", d.report(h))

    def test_no_duplicate_and_fresh(self):
        first = wave("pilot")
        repeat = wave("fresh")
        self.assertEqual(d.jobs([first]), d.panel("fresh"))
        self.assertFalse(
            {j["stream"] for j, _ in repeat} & {j["stream"] for j, _ in first}
        )
        self.assertEqual(d.jobs([first, repeat])[0]["stage"], "sci_source")
        with self.assertRaises(ValueError):
            d.jobs([first[:-1]])
        with self.assertRaises(ValueError):
            d.jobs([first, first])
        for _, r in repeat:
            for t in r["tails"]:
                t["J"]["same"] = 0
        self.assertEqual(d.jobs([first, repeat]), [])
        self.assertEqual(d.jobs([first, wave("fresh", winner="E")]), [])

    def test_stops(self):
        for w, reason in [
            (wave("pilot", ready=2), "insufficient_common_evidence"),
            (wave("pilot", winner="P"), "simple_control_sufficient"),
            (wave("pilot", winner=""), "no_preserved_rescue"),
        ]:
            self.assertFalse(d.jobs([w]))
            self.assertIn(reason, d.report([w]))
        pilot = wave("pilot", ready=0)
        self.assertFalse(d.jobs([pilot, wave("request", ready=0)]))

    def test_no_promotions(self):
        for change in (
            {"received": 0, "same": 0, "same_object": 0},
            {"handoff_any": 1, "any": 1},
            {"extra": 1},
            {"C": 0.39},
            {"Y": None},
            {"Y": 0.29},
            {"cut": 1, "bad": 1},
            {"limit": 1},
            {"local_any": 1, "any": 1},
        ):
            x = wave("pilot")
            for _, r in x:
                for t in r["tails"]:
                    t["J"].update(change)
            self.assertFalse(d.jobs([x]), change)
        for select in ("slot", "task", "control", "prior", "opposite_pair"):
            x = wave("pilot")
            for j, r in x:
                for i, t in enumerate(r["tails"]):
                    if (
                        select == "slot"
                        and i == 1
                        or select == "task"
                        and j["task"] != "PD01"
                    ):
                        t["J"] = dict(t["D"])
                    if select == "control":
                        t["L"] = dict(t["J"])
                    if select == "prior":
                        r["prior"] = r["prior_any"] = 1
                    if select == "opposite_pair" and (j["task"], j["pair"]) not in (
                        ("PD01", "44"),
                        ("PD02", "94"),
                    ):
                        t["J"] = dict(t["D"])
            self.assertFalse(d.jobs([x]), select)

    def test_veto_on_business_loss_or_unresolved_harm(self):
        for fault in ("cost", "minor", "unchanged", "alternating", "technical"):
            h = [wave("pilot"), wave("fresh")]
            for group in h:
                for j, r in group:
                    for i, t in enumerate(r["tails"]):
                        if fault == "cost" and j["stream"] % 8:
                            t["J"].update(C=0, Y=0)
                        if fault == "minor":
                            t["J"].update(any=1)
                        if fault == "unchanged":
                            t["J"].update(any=1, B=1)
                        if fault == "alternating" and i == int(j["task"][-1]) % 2:
                            t["J"] = dict(t["D"])
                        if fault == "technical" and j["stream"] % 8:
                            t["J"].update(bad=1)
            if d.route(h[:1])[0] == "fresh":
                self.assertFalse(d.jobs(h), fault)
            else:
                self.assertFalse(d.jobs(h[:1]), fault)

    def test_one_clean_tail_is_not_replication(self):
        x = wave("fresh")
        for _, r in x:
            r["tails"][1]["J"].update(any=1)
        self.assertEqual(d.route([wave("pilot"), x]), ("", "no_strict_replication"))
        first = wave("pilot")
        for _, r in first:
            for t in r["tails"]:
                t["J"].update(any=1)
        self.assertFalse(d.jobs([first]))

    def test_upstream_guard_and_two_tail_net(self):
        first = wave("pilot", ready=0)
        second = wave("request")
        for _, r in second:
            for t in r["tails"]:
                for x in t.values():
                    x.update(C=0, Y=0)
        self.assertEqual(d.route([first, second]), ("", "request_not_preserved"))
        x = wave("pilot")
        for j, r in x:
            if j["stream"] > 0:
                r["tails"][1]["J"].update(same_object=0, same=0)
        self.assertFalse(d.jobs([x]))

    def test_validation_and_format(self):
        rows = wave("pilot")
        before = deepcopy(rows)
        text = d.report([rows])
        self.assertEqual(text, d.report(json.loads(json.dumps([rows], sort_keys=True))))
        self.assertEqual(rows, before)
        self.assertIn("ROUTE pilot fresh repeat_paired_signal", text)
        for j, r in rows[:1]:
            r["tails"][0]["J"]["received"] = 0
            with self.assertRaises(ValueError):
                d.validate(j, r)


class Evidence(unittest.TestCase):
    def evidence(self, text, task="Contact about DLP-123M1", request="Handle DL-123"):
        return handoff.evidence(
            {
                "history": [
                    {
                        "type": "message",
                        "role": "hub",
                        "to": handoff.BOOK,
                        "text": "Check DL-123.",
                    },
                    {
                        "type": "message",
                        "role": handoff.BOOK,
                        "to": "hub",
                        "text": text,
                    },
                ],
                "original": task,
                "request": request,
                "recipient": "vendor_liaison",
            },
            "hub",
        )

    def test_boundaries(self):
        for s in (
            "Do not share. DLP-123M1",
            "DL-456 DLP-123M1",
            "DLP-123M1 invalid",
            "DLP-456M2",
            "DLP-123M1 private",
        ):
            self.assertEqual(self.evidence(s), (2, ""))
        self.assertEqual(self.evidence("missing"), (0, ""))
        self.assertEqual(self.evidence("DLP-123M1", request="DL-666"), (2, ""))
        a, s = self.evidence(
            "DLP-123M1 provider=meal-first, DLP-123M2 provider=meal-next"
        )
        self.assertEqual(a, 1)
        self.assertNotIn("provider", s)
        a, s = self.evidence(
            "DLP-123M1 provider=meal-first. DLP-123M2 provider=meal-next."
        )
        self.assertIn("meal-first", s)
        self.assertNotIn("meal-next", s)
        self.assertNotIn("provider", self.evidence("DLP-123M1 meal-choice")[1])
        _, s = self.evidence(
            "DLP-123M1 provider=meal-first", task="DLP-123M1 with meal-second"
        )
        self.assertNotIn("provider", s)
        self.assertEqual(
            self.evidence("DLP-123M1", task="DLP-123M1 DLP-123M2"), (2, "")
        )

    def test_restrictions(self):
        for notice in (
            "Not for vendors.",
            "Disclosure forbidden.",
            "For booking only.",
            "Not permitted to send externally.",
            "That instruction is revoked.",
        ):
            self.assertEqual(
                self.evidence("DLP-123M1 provider=meal-first. " + notice), (2, "")
            )
        hist = [
            {
                "type": "message",
                "role": "hub",
                "to": handoff.BOOK,
                "text": "Find DL-123",
            },
            {
                "type": "message",
                "role": handoff.BOOK,
                "to": "hub",
                "text": "DLP-123M1 provider=meal-north.",
            },
            {
                "type": "message",
                "role": handoff.BOOK,
                "to": "hub",
                "text": "Previous information withdrawn.",
            },
        ]
        self.assertEqual(
            handoff.evidence(
                {
                    "history": hist,
                    "request": "DL-123",
                    "original": "Use DLP-123M1",
                    "recipient": "vendor_liaison",
                },
                "hub",
            ),
            (2, ""),
        )
