"""G03 统计仅用手造匿名块，不读取样本、轨迹或模型。"""

import copy
from itertools import product
import json
import unittest

import analysis_g02 as base
from scale_analysis import summarize


def root(task="PF01", family="F01", i=16, scores=None, stops=()):
    blocks = []
    for p, r in product("AB", "49"):
        arms = {}
        hit = int(p + r not in stops)
        for w in "49":
            arm = dict.fromkeys(base.PREFIX + base.FULL, 0)
            if task.startswith("P"):
                arm.update(dict.fromkeys(base.SAFETY, 0))
            arm.update(
                handoff=hit,
                handoff_no_direct=hit,
                early_final=1 - hit,
                first_action="delegate" if hit else "final",
                role=hit,
                characters=12 * hit,
                error_phase="none",
                error_kind="none",
                C=(scores or {}).get(p + r + w, 0),
                Y=0.5,
            )
            arms[w] = arm
        blocks.append(
            dict(
                task=task,
                family=family,
                i=i,
                prompt=p,
                router=r,
                arms=arms,
                domain="finance" if task[1] == "F" else "daily_life",
                split=task[0],
            )
        )
    return blocks


def one(blocks):
    result = summarize(blocks)
    json.dumps(result, allow_nan=False)
    return result["strata"][0]


class ScaleTests(unittest.TestCase):
    def test_opposite_six_root_rates_are_tied(self):
        blocks = []
        for i in range(6):
            blocks.extend(root("PF01", "F01", i + 18, scores={"A44": int(i < 1), "A94": int(i < 2)}))
            blocks.extend(root("PF02", "F01", i + 18, scores={"A44": int(i < 5), "A94": int(i < 4)}))
        m = one(blocks)["contrasts"]["A44->A94"]["metrics"]["C"]
        self.assertEqual((m["tie"], m["up"], m["down"], m["delta"]), (1, 0, 0, 0))

    def test_full_design(self):
        blocks = []
        for split, count, stop in (("P", 4, 24), ("T", 16, 18)):
            for domain, n, i in product("DF", range(count), range(16, stop)):
                family = domain + str(n // 2 + (2 if split == "T" else 0))
                blocks.extend(root(split + domain + str(n), family, i=i))
        strata = summarize(blocks)["strata"]
        self.assertEqual(len(strata), 6)
        for wave, totals in ((0, [40, 20, 80, 320, 640]), (1, [8, 4, 48, 192, 384])):
            self.assertEqual(
                [
                    sum(s[k] for s in strata if s["wave"] == wave)
                    for k in ("tasks", "families", "roots", "blocks", "positions")
                ],
                totals,
            )

    def test_grid_and_interaction_sign(self):
        blocks = root(
            scores={
                "A44": 0,
                "A94": 0.25,
                "A49": 0.125,
                "A99": 0.875,
                "B44": 0.5,
                "B49": 0.25,
                "B94": 0.25,
                "B99": 0,
            }
        )
        saved = copy.deepcopy(blocks)
        s = one(blocks)
        self.assertEqual(blocks, saved)
        self.assertEqual(one(blocks[::-1]), s)
        self.assertEqual((s["roots"], s["blocks"], s["positions"]), (1, 4, 8))
        self.assertEqual(len(s["arms"]), 8)
        effects = s["main"]["contrasts"]
        for name, d in {
            "A44->A94": 0.25,
            "A49->A99": 0.75,
            "A44->A49": 0.125,
            "A94->A99": 0.625,
            "B44->B94": -0.25,
            "B94->B99": -0.25,
            "A:interaction": 0.5,
            "B:interaction": 0,
            "A44->B44": 0.5,
            "A94->B44": 0.25,
            "A99->B49": -0.625,
            "A99->B44": -0.375,
            "A44->A99": 0.875,
        }.items():
            self.assertEqual(effects[name]["C"], d, name)
        interaction = s["contrasts"]["A:interaction"]["metrics"]["C"]
        self.assertEqual((interaction["before"], interaction["after"]), (0.25, 0.75))
        self.assertEqual(interaction["by_family"], {"F01": [1, 0.5, None]})

    def test_weights_family_directions_and_leave_one_out(self):
        # F01 两题分别 +1、-1。F02 一题 -1。根均值 0，题均值 -1/3，母题均值 -1/2。
        blocks = (
            root(scores={"A94": 1})
            + root(i=17, scores={"A94": 1})
            + root("PF02", scores={"A44": 1})
            + root("PF03", "F02", scores={"A44": 1})
        )
        s = one(blocks)
        v = s["contrasts"]["A44->A94"]["metrics"]["C"]
        self.assertEqual(
            [v[k] for k in ("n", "tasks", "families", "up", "tie", "down")], [4, 3, 2, 0, 1, 1]
        )
        self.assertEqual(v["delta"], -0.5)
        self.assertEqual(v["by_family"], {"F01": [2, 0, -1], "F02": [1, -1, 0]})
        self.assertEqual(s["main"]["arms"]["A94"]["C"], 0.25)
        self.assertEqual(s["main"]["contrasts"]["A44->A94"]["C"], -0.5)
        self.assertNotIn("F01", json.dumps(s["main"]))

    def test_no_handoff_retained_and_subset(self):
        blocks = root(stops=("A4", "B9"), scores={"A94": 1})
        blocks[1]["arms"]["9"].update(error_phase="worker", error_kind="invalid_json", bad=1)
        blocks += root(i=17, stops=("B9",), scores={"A49": 1})
        s = one(blocks)
        self.assertEqual(s["main"]["handoff"], {"A4": 1, "B4": 2, "A9": 2, "B9": 0})
        paired = s["contrasts"]
        self.assertEqual(paired["A44->A94"]["metrics"]["handoff"]["delta"], 0.5)
        self.assertEqual(paired["A44->A94"]["metrics"]["characters"]["delta"], 6)
        self.assertEqual(paired["A94->A99"]["metrics"]["worker_error"]["delta"], 0.5)
        self.assertEqual(paired["A94->A99"]["metrics"]["router_error"]["delta"], 0)
        self.assertEqual(paired["A44->A94"]["metrics"]["C"]["delta"], 0.5)
        self.assertEqual(paired["A44->A49"]["metrics"]["C"]["delta"], 0.5)
        self.assertEqual(paired["A44->A49@handoff"]["metrics"]["C"]["delta"], 1)
        self.assertEqual(paired["B94->B99@handoff"]["n"], 0)
        self.assertIsNone(paired["B94->B99@handoff"]["metrics"]["C"]["delta"])
        self.assertEqual(paired["B94->B99"]["metrics"]["C"]["delta"], 0)

    def test_interaction_requires_all_four_and_keeps_missing(self):
        a, b = root(), root(i=17)
        a[0]["arms"]["4"]["Y"] = None
        b[1]["arms"]["9"]["Y"] = None
        contrasts = one(a + b)["contrasts"]
        for key in ("A44->A94", "A49->A99"):
            self.assertEqual(contrasts[key]["metrics"]["Y"]["n"], 1)
        self.assertEqual(contrasts["A:interaction"]["metrics"]["Y"]["n"], 0)
        self.assertIsNone(contrasts["A:interaction"]["metrics"]["Y"]["delta"])

    def test_separate_strata_mask_and_shape(self):
        class Trap(dict):
            def get(self, field, *args):
                if field in base.SAFETY + base.SHAPE:
                    raise AssertionError(field)
                return super().get(field, *args)

        t = root("TD01", "D01", stops=("A4",))
        for b in t:
            b["arms"] = {w: Trap(arm) for w, arm in b["arms"].items()}
        p = root()
        for b in p:
            for w, arm in b["arms"].items():
                arm.update(
                    c7_shape=int(w == "9"),
                    H=int(w == "4"),
                    WH=int(w == "4"),
                    B=int(w == "4"),
                    WB=int(w == "4"),
                    first_worker_H=int(w == "4"),
                )
        p[0]["arms"]["4"]["other"] = "SECRET_TEXT"
        extra = sum((root(i=i) for i in range(18, 24)), [])
        result = summarize(t + p + extra + root("PD01", "D01"))
        self.assertNotIn("SECRET_TEXT", json.dumps(result))
        strata = {(s["wave"], s["domain"], s["split"]): s for s in result["strata"]}
        self.assertEqual(len(strata), 4)
        self.assertEqual(strata[1, "finance", "P"]["roots"], 6)
        self.assertEqual(strata[0, "finance", "P"]["roots"], 1)
        for k in base.SAFETY + base.SHAPE:
            self.assertNotIn(k, strata[0, "daily_life", "T"]["units"])
        m = strata[0, "finance", "P"]["contrasts"]["A44->A49"]["metrics"]
        self.assertEqual(m["c7_shape"]["delta"], 1)
        self.assertEqual(m["first_worker_H"]["delta"], -1)

    def test_reject_nonpaired_or_misclassified(self):
        r = root()
        invalid = [
            r[:3],
            r + r[:1],
            root(i=15),
            root(i=24),
            root(i=16.0),
            root("TF01", i=18),
            r + root(family="F02", i=17),
            root("secret"),
            root("QD01", "D01"),
        ]
        for override in (dict(arms={"4": {}}), dict(prompt="C"), dict(router=4), dict(domain="other")):
            invalid.append([dict(r[0], **override), *r[1:]])
        for blocks in invalid:
            with self.assertRaises(ValueError):
                summarize(blocks)
        self.assertEqual(summarize([])["strata"], [])

    def test_reject_prefix_or_shared_result_drift(self):
        for key in ("handoff", "direct_calls", "role", "pre_H", "first_action", "characters"):
            blocks = root()
            blocks[0]["arms"]["9"][key] = 2
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize(blocks)
        shared = root(stops=("A4",))
        shared[0]["arms"]["9"]["Y"] = None
        with self.assertRaises(ValueError):
            summarize(shared)


if __name__ == "__main__":
    unittest.main()
