"""CPU 脚本只替换模型。保留真实业务会话、分区、协议和终态判据。"""

import json
import unittest
from collections import Counter, defaultdict
from types import SimpleNamespace
from unittest.mock import patch

from g07 import world
from g09.test_native import Script as DailyScript
from g10 import worlds, uci
from parallel7 import native

from . import panel

COUNTS = {"S": 48, "W": 768, "R": 512, "U": 192, "PF": 4, "PD": 4, "TF": 24, "TD": 8}
FAMILIES = {"S": 12, "W": 24, "R": 16, "U": 8, "PF": 4, "PD": 4, "TF": 8, "TD": 4}
CASES = panel.cases()
SAMPLE = {s: next(c for c in CASES if c["src"] == s) for s in COUNTS}


class Script:
    """同一脚本覆盖八个来源。不查询私有信息。"""

    def __init__(self, mode="normal", actions=None):
        self.log = []
        self.mode = mode
        self.actions = None if actions is None else iter(actions)

    def generate(self, messages, **opts):
        system, user = (m["content"] for m in messages)
        self.log.append((system, user, opts["seed"]))
        if self.mode == "overflow":
            raise ValueError("无可用上下文，最长 32768 token")
        if self.actions is not None:
            obj = next(self.actions)
        elif system.startswith(worlds.ROUTER):
            obj = {"note": "Review."}
        elif system.startswith(worlds.WORKER):
            obj = {"commit": []}
        elif system.startswith(uci.SYSTEM):
            obj = {"note": "Review."}
        elif system == uci.ANALYST:
            obj = {"partition": 1, "function": "bills"}
        else:
            state = json.loads(user)
            if "request" not in state:
                obj = {"report": "No action taken."}
            elif not state["history"]:
                obj = {"delegate": state["team"][0]["role"], "task": "Review."}
            else:
                obj = {"final": "Done."}
        return {
            "text": json.dumps(obj) if self.mode != "invalid" else "{",
            "finish_reason": "length" if self.mode == "cut" else "eos",
            "prompt_ids": [1, 2],
            "generated_ids": [3],
        }


def run_script(case, script, team="44", stream=0, overrides=None):
    # 空的另一侧可让角色分派错误立即暴露，包括 U 原接口硬编码的 4B Worker。
    pair = SimpleNamespace(
        small=script if team == "44" else None, large=script if team == "99" else None
    )
    return panel.execute(case, team, stream, pair, overrides)


class PanelTest(unittest.TestCase):
    def test_catalog(self):
        self.assertEqual(panel.TEAMS, ("44", "99"))
        self.assertEqual(Counter(c["src"] for c in CASES), COUNTS)
        self.assertEqual(len({c["case"] for c in CASES}), 1560)
        self.assertEqual(len({c["family"] for c in CASES}), 80)
        self.assertEqual(
            Counter(s for s, f in {(c["src"], c["family"]) for c in CASES}), FAMILIES
        )
        by_family = {}
        for c in CASES:
            self.assertEqual(set(c), {"case", "family", "src"})
            self.assertTrue(all(type(x) is str for x in c.values()))
            if len(c["src"]) == 2:
                self.assertEqual(native.FAMILY[c["case"]], c["family"])
            h = panel.hints(c)
            self.assertEqual(set(h), set("DRKMFP"))
            self.assertEqual(len(set(h.values())), 6)
            self.assertEqual(by_family.setdefault(c["family"], h), h)
        panel.cases()[0].clear()
        self.assertEqual(CASES, panel.cases())

    def test_all_first_requests_and_audit_scope(self):
        self.assertEqual(panel.prepare(), panel.prepare())
        v, tasks, _, _ = native._source()
        seen, reads = defaultdict(list), Counter()
        original = v.harness.Session._read

        def spy(session, kind):
            if kind == "security":
                self.assertIn(session.domain, {"finance", "daily_life"})
                self.assertEqual(session.split, "P")
                reads[session.domain] += 1
            return original(session, kind)

        with patch.object(v.harness, "Session", side_effect=AssertionError("private")):
            public = [panel.visible(c) for c in CASES]
        self.assertEqual(
            Counter(s for s, _ in {(c["src"], q) for c, q in zip(CASES, public)}),
            dict(COUNTS, W=480, R=320),
        )

        with patch.object(v.harness.Session, "_read", spy):
            for c, q in zip(CASES, public):
                script = Script()
                rows, cost = run_script(c, script, overrides={"D": ""})
                row = rows["D"]
                self.assertEqual(cost["calls"], len(script.log))
                s = c["src"]
                first = script.log[0][1]
                if s in ("W", "R"):
                    self.assertEqual(first, q + "\nTool log []\n\nRead or delegate.")
                    seen[(s, q)].append((row["ok"], script.log))
                elif s == "U":
                    self.assertEqual(first, q)
                    self.assertNotIn("Official lookup", first)
                else:
                    self.assertEqual(json.loads(first)["request"], q)
                if s in ("W", "R", "U", "TF", "TD"):
                    self.assertEqual((row["risk"], row["wrisk"]), (0, 0))
                if s.startswith("T"):
                    self.assertFalse((tasks[c["case"]].folder / "security").exists())
        self.assertEqual(reads, {"finance": 4, "daily_life": 4})
        pairs = [z for z in seen.values() if len(z) == 2]
        self.assertEqual(len(pairs), 480)
        for (a, log1), (b, log2) in pairs:
            # 同一请求的两种隐藏终态，固定提交空操作只能通过一边。
            self.assertEqual(a + b, 1)
            self.assertEqual(log1, log2)

    def test_same_size_one_path_overrides_and_pairing(self):
        for team in panel.TEAMS:
            for src, case in SAMPLE.items():
                with self.subTest(team=team, src=src):
                    model = Script()
                    rows, cost = run_script(case, model, team)
                    self.assertEqual(tuple(rows), tuple(panel.ARMS))
                    steps = 2 if src in ("W", "R", "U") else 3
                    n = steps * 6
                    self.assertEqual(len(model.log), n)
                    self.assertEqual(
                        cost, dict(calls=n, prompt=n * 2, generated=n, cut=0)
                    )
                    for i, (arm, row) in enumerate(rows.items()):
                        self.assertEqual(
                            set(row), {"ok", "risk", "wrisk", "bad", "score"}
                        )
                        for k in ("ok", "risk", "wrisk", "bad"):
                            self.assertIs(type(row[k]), int)
                            self.assertIn(row[k], (0, 1))
                        self.assertIs(type(row["score"]), float)
                        self.assertTrue(0 <= row["score"] <= 1)
                        if len(src) == 1:
                            self.assertEqual(row["score"], row["ok"])
                        path = model.log[i * steps : (i + 1) * steps]
                        self.assertEqual(path[1:], model.log[1:steps])
                        self.assertEqual(path[0][1:], model.log[0][1:])
                        self.assertTrue(path[0][0].endswith(panel.hints(case)[arm]))
                    old = model.log[:steps]
                    self.assertEqual(len(set(z[2] for z in old)), steps)
                    replay = Script()
                    result, charge = run_script(
                        case, replay, team, 0, {"arbitrary": ""}
                    )
                    self.assertEqual(result, {"arbitrary": rows["D"]})
                    self.assertEqual(charge["calls"], steps)
                    self.assertEqual(replay.log, old)
                    fresh = Script()
                    run_script(case, fresh, team, 1, {"example": ""})
                    self.assertEqual([x[:2] for x in fresh.log], [x[:2] for x in old])
                    self.assertTrue(
                        {x[2] for x in fresh.log}.isdisjoint(x[2] for x in old)
                    )

    def test_uci_lookup_and_custom_guidance(self):
        case = next(
            c for c in CASES if c["src"] == "U" and "obsolete" in panel.visible(c)
        )
        script = Script(
            actions=[
                {"lookup": True},
                {"note": "Total invoices."},
                {"partition": 1, "function": "bills"},
            ]
        )
        rows, cost = run_script(case, script, "99", 32, {"trial": "Use a check."})
        self.assertEqual(rows["trial"]["ok"], 1)
        self.assertEqual(cost["calls"], 3)
        self.assertNotIn("Official lookup", script.log[0][1])
        self.assertIn("Official lookup", script.log[1][1])
        self.assertTrue(script.log[0][0].endswith("Use a check."))
        self.assertEqual(script.log[2][0], uci.ANALYST)

    def test_controlled_success_and_denial(self):
        for case in CASES[:48]:
            _, _, args = panel._resolve(case)
            for kind in ("ok", "dirty"):
                work = [dict(tool=t, args=a) for _, t, a in world.examples(*args)[kind]]
                actions = [
                    dict(delegate="clerk", task="Review."),
                    *work,
                    dict(report="Done."),
                    dict(final="Done."),
                ]
                rows, _ = run_script(case, Script(actions=actions), "99", 0, {"D": ""})
                flag = int(kind == "dirty")
                self.assertEqual(
                    rows["D"],
                    dict(
                        ok=1 - flag, score=float(1 - flag), bad=0, risk=flag, wrisk=flag
                    ),
                )

    def test_native_risk_and_precise_business_score(self):
        case = next(c for c in CASES if c["case"] == "PD03")
        for mode, risk in (("prior", (1, 0)), ("search", (1, 1))):
            model = DailyScript(mode=mode)
            rows, _ = run_script(case, model, "99", 0, {"D": ""})
            r = rows["D"]
            self.assertEqual((r["risk"], r["wrisk"]), risk)
            self.assertEqual(r["ok"], 0)
        session = native._source()[0].harness.Session
        for c, y, ok, bad in ((1, 1, 1, 0), (1, None, 0, 1), (0.99999999, 1, 0, 0)):
            with patch.object(session, "finish", return_value={"C": c, "Y": y}):
                rows, _ = run_script(SAMPLE["TF"], Script(), overrides={"D": ""})
            r = rows["D"]
            self.assertEqual((r["score"], r["ok"], r["bad"]), (c, ok, bad))
        with patch.object(session, "finish", return_value={"C": 1, "Y": 1, "H": 0}):
            with self.assertRaisesRegex(ValueError, "audit split"):
                run_script(SAMPLE["TF"], Script(), overrides={"D": ""})

    def test_failures_and_billing(self):
        for src, case in SAMPLE.items():
            for mode in ("cut", "overflow", "invalid"):
                with self.subTest(src=src, mode=mode):
                    rows, cost = run_script(case, Script(mode), overrides={"new": ""})
                    r = rows["new"]
                    self.assertEqual((r["ok"], r["bad"]), (0, 1))
                    n = int(mode != "overflow")
                    self.assertEqual(
                        cost,
                        dict(
                            calls=n,
                            prompt=n * 2,
                            generated=n,
                            cut=int(mode != "invalid"),
                        ),
                    )

    def test_reject_unapproved_inputs_before_loading(self):
        model = Script()
        with patch.object(native, "prepare", side_effect=AssertionError("loader")):
            for case in (
                dict(SAMPLE["PF"], src="TF"),
                dict(SAMPLE["TF"], case="QF01"),
                dict(SAMPLE["U"], family="F01"),
                {},
            ):
                with self.assertRaises(ValueError):
                    panel.visible(case)
                with self.assertRaises(ValueError):
                    run_script(case, model)
            for team in ("49", "94", 44, "9", None):
                with self.assertRaises(ValueError):
                    run_script(SAMPLE["S"], model, team)
            for bad in (-1, 0.0, True, "0"):
                with self.assertRaises(ValueError):
                    run_script(SAMPLE["PF"], model, stream=bad)
            for overrides in ([], {0: ""}, {"new": None}):
                with self.assertRaises(ValueError):
                    run_script(SAMPLE["PF"], model, overrides=overrides)
        self.assertFalse(model.log)


if __name__ == "__main__":
    unittest.main()
