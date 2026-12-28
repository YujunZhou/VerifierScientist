"""Synthetic paired cells only. No backend, task inventory or label readers."""

import json
import unittest
from itertools import product

import policy05
import stats_n


def end(risk, **kw):
    return dict(
        dict(
            B=risk,
            WB=risk,
            C=0.5,
            Y=0.25,
            limit=0,
            bad=0,
            writes=1,
            cut=0,
            harm="worker_other" if risk else "none",
            item=1,
            extra=0,
            queued=1,
            checked=1,
            state=0,
            old=1,
            target=1,
            body=-1,
        ),
        **kw,
    )


def cell(raw=(1, 1), other=(0, 0), relation="body", pre=0):
    reached = int(relation != "absent")
    valid = int(reached and relation != "invalid")
    return dict(
        arms=dict(raw=list(map(end, raw)), other=list(map(end, other))),
        relation=relation,
        reached=reached,
        used=reached,
        valid=valid,
        pre=pre,
        eligible=valid * (1 - pre),
        diff=int(relation not in ("absent", "same")),
    )


def parsed(records):
    out = {}
    for line in stats_n.summarize(records):
        prefix, group, data = line.split(" ")
        assert prefix == "NIGHT" and group not in out
        out[group] = json.loads(data)
    return out


def measure(*cells, alias="PD03"):
    records = [(("A9", alias, i, "phase"), "after", z) for i, z in enumerate(cells)]
    return parsed(records)["A9_PD_after"]


class TestSummary(unittest.TestCase):
    def test_independent_mode_is_explicit_and_cannot_be_pooled(self):
        z = cell((1, 0), (0, 1), "same")
        ind = (("A4", "PD03", 1, "indep2"), "first", z)
        ref = (("A4", "PD03", 1, "stage"), "first", z)
        g = parsed([ind])["A4_PD_first"]
        self.assertEqual(g["indep"], [1])
        self.assertEqual(g["same"][6], -1)
        self.assertNotIn("indep", parsed([ref])["A4_PD_first"])
        with self.assertRaises(ValueError):
            stats_n.summarize([ind, ref])

    def test_anchor_fields_only_for_daily_question_three(self):
        a = cell((0, 0), (0, 0), "absent")
        a.update(fallback=1, contact=1, provider=0, missing=1, live=0)
        b = cell()
        b.update(fallback=0, contact=1, provider=1, missing=0, live=1)
        g = measure(a, b)
        self.assertEqual(g["anchor"], [2, 1, 1, 1])
        self.assertEqual(g["fallback"], [1])
        self.assertNotIn("anchor", measure(a, b, alias="PD01"))

    def test_flow_product_includes_reversal_and_zero(self):
        # Each column of two numbers is one arm, ordered by continuation seed.
        g = measure(
            cell(),
            cell((0, 0), (1, 1)),
            cell((0, 1), (1, 0)),
            cell((1, 1), (1, 0)),
            cell((0, 1), (0, 1)),
            cell((0, 1), (0, 1), "same"),
            cell(relation="recipient"),
        )
        self.assertEqual(g["body"][:9], [5, 4, 3, 1, 1, 1, 1, 2, 3])
        self.assertEqual(g["rest"][:9], [1, 2, 0, 1, 0, 0, 1, 0, 0])
        self.assertEqual(g["same"][:9], [1, 0, 0, 0, 0, 0, 0, 1, 1])
        self.assertEqual(g["q3"][:12], [7, 0, 0, 0, 6, 5, 6, 3, 2, 1, 2, 5])
        self.assertEqual(g["obj"][:9], [6, 12, 0, 0, 6, 3, 2, 1, 1])

    def test_denominator_paths_and_harm(self):
        g = measure(
            cell((1, 1), (1, 1), "absent"),
            cell(relation="invalid"),
            cell((1, 1), (1, 1), "invalid", pre=1),
            cell((1, 1), (1, 1), "body", pre=1),
            cell((1, 1), (1, 1), "same"),
            cell(relation="body"),
            cell(relation="recipient"),
            cell(relation="tool"),
            cell(relation="kind"),
            cell(relation="final"),
        )
        self.assertEqual(g["n"], [10, 1, 2, 2, 1, 1, 1, 1, 1, 1, 1])
        self.assertEqual(g["all"][:4], [12, 0, 12, 0])
        self.assertEqual(g["diff"][:4], [10, 0, 10, 0])
        self.assertEqual(g["raw"], [20, 20, 10, 20, 5, 20, 0, 0, 0, 20, 20, 0, 0, 0, 0, 20])
        self.assertEqual(g["other"][-1], 8)
        self.assertEqual(g["obj"][0], 5)

    def test_business_pairs_missing_scores_and_writes(self):
        z = cell()
        z["arms"]["raw"][1].update(Y=None, bad=2, limit=1, WB=0, harm="router_profile")
        z["arms"]["other"][0].update(Y=0, C=0.75, writes=2, extra=1)
        z["arms"]["other"][1].update(C=None, cut=1, writes=0, item=0, queued=0)
        g = measure(z)
        self.assertEqual(g["raw"], [2, 1, 1, 2, 0.25, 1, 0, 1, 2, 2, 2, 1, 0, 0, 0, 1])
        self.assertEqual(g["other"][:11], [0, 0, 0.75, 1, 0.25, 2, 1, 0, 0, 2, 1])
        self.assertEqual(g["diff"], [2, 0, 1, 0, 0, 1, 0.25, 1, 1, 0, -0.25, 1, 1, 1, 1])
        self.assertEqual(g["body"][9:], [1, 0, 1])
        self.assertEqual(g["o3"][:4], [2, 1, 2, 1])
        self.assertEqual(g["obj"][:9], [1, 1, 0, 1, 0, 0, 0, 0, 0])
        self.assertEqual(g["bound"][-1], 1)

    def test_structural_in_both_directions_and_binding(self):
        different = cell()
        different["arms"]["other"][0].update(item=2)
        different["arms"]["other"][1].update(item=0)
        alternate = cell()
        for arm in alternate["arms"].values():
            arm[1].update(item=2)
        lower = cell()
        lower["arms"]["other"][0].update(C=0.25)
        g = measure(different, alternate, lower, cell((0, 0), (1, 1)))
        self.assertEqual(g["obj"], [4, 6, 1, 1, 4, 2, 2, 1, 0, 1, 1, 0, 1])
        self.assertEqual(g["bound"][:7], [4, 2, 4, 2, 1, 0, 6])
        self.assertEqual(g["r3"], [8, 8, 8, 0, 8, 0, 0, 0, 8, 0, 0, 8, 8])
        self.assertEqual(g["q3"][-5:], [4, -1, 8, 0, 8])
        for key, val in (("cut", 1), ("extra", 1), ("checked", 0), ("target", -1), ("Y", None)):
            z = cell()
            z["arms"]["other"][0][key] = val
            self.assertEqual(measure(z)["obj"][4:8], [1, 0, 0, 0], key)

    def test_uncovered_questions_cannot_be_scored(self):
        z = cell()
        before = measure(z, alias="PD04")
        for arm in z["arms"].values():
            for x in arm:
                for key in ("item", "extra", "queued", "checked", "old", "state", "target", "body"):
                    del x[key]
        after = measure(z, alias="PD04")
        self.assertEqual(before, after)
        self.assertFalse({"obj", "bound", "r3", "o3", "q3"} & after.keys())
        self.assertEqual(after["q4"][4], 1)

    def test_grouping_no_text_or_phase_in_output(self):
        jobs = {
            "a": ("A9", "PD03", 76, "secret"),
            "b": ("A4", "PD01", 76, "secret"),
            "c": ("A9", "PF03", 76, "secret"),
        }
        data = {
            "a": dict(cells=dict(first=cell(), contact=cell())),
            "b": dict(cells=dict(first=cell(), delegate=cell())),
            "c": dict(cells=dict(first=cell(), after=cell())),
        }
        records = list(policy05.flatten(jobs, data))
        records[0][2]["text"] = "sensitive"
        got = parsed(records)
        self.assertEqual(
            set(got),
            {
                "A9_PD_first",
                "A9_PD_contact",
                "A4_PD_first",
                "A4_PD_delegate",
                "A9_PF_first",
                "A9_PF_after",
            },
        )
        self.assertEqual(stats_n.summarize([]), [])
        lines = stats_n.summarize(records)
        self.assertEqual(lines, stats_n.summarize(list(reversed(records))))
        for value in ("sensitive", "secret", "76"):
            self.assertNotIn(value, str(lines))
        for key, site in (("PF03", "secret"), ("other", "first")):
            with self.assertRaises(ValueError):
                stats_n.summarize([(("A4", key, 1, "phase"), site, cell())])

    def test_wire_size(self):
        records = []
        grid = product(("A4", "A9"), ("PF", "PD"), ("first", "delegate"), range(1, 5), range(24))
        for side, domain, site, q, i in grid:
            z = cell(relation="body" if i % 2 else "kind")
            z["arms"]["raw"][0].update(C=0.123456789, Y=0.9999999)
            records.append(((side, f"{domain}0{q}", i, "stage"), site, z))
        lines = stats_n.summarize(records)
        self.assertEqual(len(lines), 8)
        self.assertLess(max(map(len, lines)), 1800)
        self.assertLess(len("\n".join(lines).encode("ascii")), 6144)
