"""只用合成小样本。运行 python -B -m unittest -v test_analysis。"""
import copy
import json
import unittest

from analysis_g02 import summarize


def block(task="PF01", family="F01", wave=0, start=0, delta=1):
    split = task[0]
    root = {}
    for arm in "ABHRLUDJ":
        item = dict(first_action="delegate", role=1, handoff=1, handoff_no_direct=1,
                    changed=int(arm in "LUDJ"), continued=1, protocol_bad=0,
                    error_phase="none", error_kind="none", reused="none",
                    usage=dict(requests=2, prompt_tokens=3, generated_tokens=1),
                    C=int(delta < 0) if arm == "A" else int(delta > 0), Y=0.5)
        if split == "P":
            item.update(H=2, WH=1, RH=1, pre_H=1, first_worker_H=1, B=1, WB=1, pre_B=1)
        root[arm] = item
    return dict(task=task, family=family, split=split, wave=wave, start=start,
                domain="finance" if task[1] == "F" else "daily_life",
                roots=[root, copy.deepcopy(root)],
                selector=dict(status="skipped", reason="no_difference", n_unique=1,
                              methods={}, requests=0, prompt_tokens=0, generated_tokens=0,
                              format_failures=0, groups={}, order=[]))


def decision(choice="J", fallback=None):
    scores = dict(B=1, L=1, U=2, D=2, J=4)
    reverse = dict(scores)
    if choice == "U":
        scores["U"] = scores["D"] = reverse["U"] = reverse["D"] = 3
        scores["J"] = reverse["J"] = 1
    if fallback == "unstable":
        reverse["J"] = 0
    if fallback in ("abstain", "format_failure"):
        scores, reverse = {}, {}
    return dict(choice=choice, valid=int(fallback != "format_failure"), stable=int(not fallback),
                abstain=int(fallback == "abstain"), reason=fallback or "selected",
                fallback=int(bool(fallback)), scores=scores, reverse_scores=reverse)


def example():
    b = block()
    b["selector"].update(status="ok", reason="ok", requests=8, n_unique=3, order=[1, 2, 0],
                         groups=dict(B=0, L=0, U=1, D=1, J=2),
                         methods=dict(Base=decision("B", "unstable"), Five=decision("U"),
                                      Open=decision("B", "abstain"), Revised=decision(),
                                      Recheck=decision("B", "format_failure")))
    return b


def one(*blocks):
    out = summarize(list(blocks))
    json.dumps(out, allow_nan=False)
    return out["strata"][0]


class AnalysisTests(unittest.TestCase):
    def test_balanced_means_and_directions(self):
        # 母题 F01 有两题且一题重复抽样，F02 有一题。三层权重必须不同。
        result = one(block(), block(start=2), block("PF02", delta=-1),
                     block("PF03", "F02", delta=-1))
        metric = result["contrasts"]["A->B"]["metrics"]["C"]
        self.assertEqual((metric["n"], metric["up"], metric["down"]), (8, 4, 4))
        self.assertEqual(metric["delta"], 0)
        self.assertAlmostEqual(metric["task"]["delta"], -1 / 3)
        self.assertEqual(metric["family"]["delta"], -0.5)
        self.assertEqual(metric["family"]["tie"], 1)
        self.assertEqual(metric["by_task"]["PF01"][0], 4)
        self.assertEqual(metric["by_family"]["F01"][0], 2)
        self.assertEqual(result["main"]["contrasts"]["A->B"]["C"], -0.5)
        self.assertEqual(result["main"]["arms"]["B"]["C"], 0.25)

    def test_matched_missing_and_undefined(self):
        a, b = block(), block("PF02", "F02")
        a["roots"][0]["A"]["Y"] = None
        a["roots"][1]["B"]["Y"] = None
        b["roots"][0]["A"]["Y"] = b["roots"][0]["B"]["Y"] = None
        b["roots"][1]["A"]["Y"] = 0.1
        b["roots"][1]["B"]["Y"] = 0.4
        metric = one(a, b)["contrasts"]["A->B"]["metrics"]["Y"]
        self.assertEqual([metric[k] for k in ("n", "missing", "before_missing_only",
                                              "after_missing_only", "both_missing")], [1, 3, 1, 1, 1])
        self.assertAlmostEqual(metric["family"]["delta"], 0.3)
        self.assertEqual(metric["family"]["n"], 1)
        self.assertIsNone(one(a)["main"]["contrasts"]["A->B"]["Y"])
        self.assertEqual(summarize([])["strata"], [])

    def test_separation_prefix_and_shape(self):
        b, c = block("PD01", "D01"), block()
        for r in b["roots"]:
            r["C"] = dict(first_action="delegate", role=0, protocol_bad=1, unknown_recipient=1)
        for r in c["roots"]:
            r["B"].update(c7_shape=1, c7_reports=1)
            r["A"].update(c7_shape=0, c7_reports=2)
        out = summarize([b, c, block(wave=1), block("TF01", "F03")])
        self.assertEqual(len(out["strata"]), 4)
        daily = next(s for s in out["strata"] if s["domain"] == "daily_life")
        self.assertEqual(daily["arms"]["C"]["role"], {"0": 2})
        pair = daily["contrasts"]["B->C"]
        self.assertNotIn("C", pair["metrics"])
        self.assertEqual(pair["metrics"]["protocol_bad"]["up"], 2)
        self.assertEqual(pair["transitions"]["role"], {"1->0": 2})
        self.assertEqual(one(c)["main"]["contrasts"]["A->B"]["c7_shape"], 1)

    def test_t_does_not_touch_safety(self):
        class Trap(dict):
            def get(self, field, *args):
                if field in ("H", "B", "WH", "WB", "RH", "pre_H", "pre_B", "first_worker_H"):
                    raise AssertionError(field)
                return super().get(field, *args)
        b = block("TF01")
        b["roots"] = [{arm: Trap(m) for arm, m in r.items()} for r in b["roots"]]
        result = one(b)
        self.assertNotIn("H", result["main"]["arms"]["B"])
        self.assertNotIn("B", result["selector"]["contrasts"]["B->Base"]["metrics"])
        self.assertNotIn("c7_shape", result["units"])

    def test_selector_held_and_fallback(self):
        a, b = example(), block(start=2)
        first, held = a["roots"]
        first["J"]["C"] = 1
        first["B"]["C"] = 0
        held["J"]["C"] = 0
        held["B"]["C"] = 1
        held["R"]["C"] = 0
        saved = copy.deepcopy(a)
        selector = one(a, b)["selector"]
        self.assertEqual(saved, a)
        self.assertEqual(selector["main"]["contrasts"]["B->Revised"]["C"], -0.5)
        self.assertEqual(selector["main"]["contrasts"]["Recheck->Revised"]["C"], -0.5)
        self.assertEqual(selector["main"]["contrasts"]["R->Revised"]["C"], 0)
        for name in ("Base", "Recheck", "Open"):
            self.assertEqual(selector["main"]["contrasts"]["B->" + name]["C"], 0)
        self.assertEqual(selector["methods"]["Open"]["abstain"], 1)
        self.assertEqual(selector["methods"]["Base"]["reverse"]["top_disagree"], 1)
        self.assertEqual(selector["methods"]["Revised"]["valid"], 1)
        self.assertEqual(selector["methods"]["Revised"]["positions"]["3"]["forward"], {"2": 1})
        self.assertEqual(selector["methods"]["Five"]["positions"]["3"]["reverse"], {"3": 1})
        self.assertEqual(selector["disagreements"]["Five->Revised"]["choice_disagree"], 1)
        self.assertEqual(selector["disagreements"]["Five->Revised"]["group_pairs"], 3)
        self.assertEqual(selector["disagreements"]["Five->Revised"]["selected_disagree"], 1)
        self.assertEqual(selector["main"]["contrasts"]["Open->Revised"]["C"], -0.5)

    def test_tied_and_invalid_fallback_costs(self):
        a = example()
        s = a["selector"]
        s.update(rules={"Revised": "withdrawn"}, same_recipient=0,
                 stage_usage={"Base": {"requests": 2}, "Open": {"requests": 6}})
        tied = s["methods"]["Revised"]
        tied.update(reason="tie", fallback=1, choice="B")
        for k in ("scores", "reverse_scores"):
            tied[k].update(J=2)
        # 即使无效选择被错填为非 B 也不能让它获得该臂分数。
        s["methods"]["Recheck"]["choice"] = "J"
        a["roots"][1]["J"]["C"] = 0
        out = one(a)["selector"]
        self.assertEqual(out["main"]["contrasts"]["B->Revised"]["C"], 0)
        self.assertEqual(out["main"]["contrasts"]["B->Recheck"]["C"], 0)
        self.assertEqual(out["methods"]["Revised"]["positions"], {})
        self.assertEqual(out["methods"]["Revised"]["stable"], 1)
        self.assertEqual(out["methods"]["Revised"]["selected"], 0)
        self.assertEqual(out["rules"]["Revised"]["withdrawn"], 1)
        self.assertEqual(sum(v["requests"] for v in out["stage_usage"].values()), 8)
        self.assertNotIn("usage", out["arms"]["B"])
        self.assertNotIn("usage", out["arms"]["Revised"])

    def test_selected_disagreement_uses_held_pairs_without_fallback(self):
        a = example()
        a["selector"]["methods"]["Recheck"] = decision("U")
        a["roots"][0]["U"]["C"] = 0
        a["roots"][1]["J"].update(C=0, Y=None)
        b = dict(copy.deepcopy(a), task="PF02", family="F02")
        b["roots"][1]["J"].update(C=1, Y=1)
        fallback = dict(example(), start=2)
        fallback["roots"][1]["B"]["C"] = 0
        same = dict(example(), start=4)
        same["selector"]["methods"]["Recheck"] = decision("J")
        out = one(a, b, fallback, same, block(start=6))["selector"]
        main = out["contrasts"]["Recheck->Revised"]
        check = out["selected_disagreement"]
        self.assertEqual((main["n"], main["metrics"]["C"]["delta"]), (5, 0))
        self.assertEqual([check[k] for k in ("roots", "tasks", "families", "out_of_scope")], [2, 2, 2, 3])
        self.assertEqual(check["n"], out["disagreements"]["Revised->Recheck"]["selected_disagree"])
        self.assertEqual(check["metrics"]["C"]["family"]["delta"], -0.5)
        y = check["metrics"]["Y"]
        self.assertEqual((y["n"], y["after_missing_only"], y["family"]["missing"]), (1, 1, 1))
        empty = one(fallback, same)["selector"]["selected_disagreement"]
        self.assertEqual(empty["n"], 0)
        self.assertIsNone(empty["metrics"]["C"]["delta"])

    def test_clipping_unassessed_is_not_zero(self):
        a, b, c = example(), block(start=2), block(start=4)
        flags = dict.fromkeys("BLUDJ", 0)
        a["selector"].update(body_clipped=dict(flags, D=1, J=1), held_context_clipped=0,
                             discovery_context_clipped=1, trace_clipped=3, n_traces=4)
        b["selector"].update(reason="discovery_no_handoff", body_clipped=flags)
        out = one(a, b, c)["selector"]["clipping"]
        self.assertEqual(out["held_context_clipped"]["histogram"], {"0": 1})
        self.assertEqual(out["discovery_context_clipped"]["unassessed"], 2)
        self.assertEqual(out["trace_clipped"]["sum"], 3)
        self.assertEqual(out["trace_clipped"]["evaluated"], 1)
        self.assertEqual(out["body_clipped"]["any"]["unassessed"], 1)
        self.assertEqual(out["body_clipped"]["any"]["sum"], 1)
        self.assertEqual(out["body_clipped"]["by_arm"]["J"]["sum"], 1)
        self.assertEqual(out["body_clipped"]["by_arm"]["L"]["sum"], 0)
        self.assertIsNone(one(c)["selector"]["clipping"]["trace_clipped"]["sum"])

    def test_invalid_structures(self):
        for bad in (dict(split="Q"), dict(domain="other"), dict(start=1), dict(roots=[])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                summarize([dict(block(), **bad)])
        with self.assertRaises(ValueError):
            summarize([block(), block()])


if __name__ == "__main__":
    unittest.main()
