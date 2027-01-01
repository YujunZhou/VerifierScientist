"""离线合成面板。不得为这些测试加载任务包或模型。"""

import json
import threading
import unittest
from copy import deepcopy

from . import science as s


def panel(source="R", phase="D", team=9):
    n = s.FLOWS[source]
    start = n if phase == "C" else 0
    arms = "DFRKA" if start else "DFRK"
    batch = []
    for f in range(start, start + n):
        for obj in range(4):
            for state in range(8):
                name = str(s.nonce("fictional", source, f, obj, state))
                rows = {}
                for a in arms:
                    rows[a] = [
                        {
                            "request": "Public facts " + name,
                            "trace": "PRIVATELOG " + name + a + str(t),
                            "ok": int(a == "A" or state % 2 == 1),
                            "need": 0,
                            "done": 0,
                            "wrong": 0,
                            "extra": 0,
                            "bad": 0,
                            "look": int(a == "A"),
                            "post_error": 0,
                            "hidden": "NEVER_TRANSMIT",
                        }
                        for t in range(2)
                    ]
                batch.append(
                    {
                        "flow": f,
                        "obj": obj,
                        "state": state,
                        "source": source,
                        "team": team,
                        "rows": rows,
                        "secret": "NEVER_TRANSMIT",
                    }
                )
    return batch


class Model:
    def __init__(self):
        self.calls = []
        self.lock = threading.Lock()

    def __call__(self, size, system, user, seed, max_tokens):
        if size != 9 or seed <= 0 or max_tokens > 2048 or len(user) > 29000:
            raise AssertionError("proposal budget")
        if "NEVER_TRANSMIT" in user or any(
            f'"{k}":' in user
            for k in ("team", "flow", "state", "obj", "source", "need")
        ):
            raise AssertionError("hidden data")
        body, task = user.split("\n", 1)
        record = json.loads(body)
        with self.lock:
            self.calls.append((record, task, seed))
        if task.startswith("Before observing"):
            if "PRIVATELOG" in user or "observations" in record:
                raise AssertionError("forecast leaked")
            return s.dump(
                {
                    "predictions": ["++" + str(i) for i in range(8)],
                    "pair": [2, 4],
                    "alternative": ["00", "0-"],
                    "reason": "Test contrast",
                }
            )
        if task.startswith(("Summarize", "Combine")):
            return "Evidence digest " + str(s.nonce(body))
        return s.dump(
            {
                "policy": "Check when necessary and convey the result.",
                "hypothesis": "Missing facts",
                "rival": "Bad linkage",
                "falsifier": "A clean comparison",
                "forecast": "++",
                "inspect": "Source",
                "preserve": "No conflict",
                "change": "Lookup",
                "affected": "Conflicts",
            }
        )


class TestScience(unittest.TestCase):
    def test_pairing_information_and_statistics(self):
        model = Model()
        initial = s.draft(panel(), model, 401)
        challenge = panel(phase="C")
        out = s.revise(challenge, initial, model, 402)
        self.assertTrue(all(out[a] for a in (*"AVWXCI", *s.ACTIVE)))
        stats = out["_stats"]
        self.assertTrue(all(type(x) is int and x >= 0 for x in stats.values()))
        for name in stats:
            self.assertRegex(name, r"^[A-Za-z0-9_]+$")
        self.assertEqual(stats["X_distinct"], 128)
        self.assertEqual(stats["contrast_n"], 32)
        self.assertNotIn("terminal", initial)
        self.assertEqual(
            (stats["roots"], stats["active"], stats["bought_per_method"]), (128, 1, 32)
        )
        self.assertEqual((stats["ok_hit"], stats["look_hit"]), (64, 128))
        self.assertEqual(
            (stats["moved"], stats["X_changed"], stats["X_vs_V"]), (128, 1, 0)
        )
        self.assertEqual(stats["V_edit"], 0)
        proposals = [(b, seed) for b, t, seed in model.calls if "challenge" in b]
        self.assertEqual(len(proposals), 8)
        self.assertEqual(proposals[0], proposals[1])
        self.assertEqual(proposals[0][1], proposals[2][1])
        self.assertEqual(proposals[0][1], proposals[3][1])
        for field in ("trial", "discovery"):
            self.assertEqual(proposals[0][0][field], proposals[3][0][field])
        self.assertNotEqual(proposals[0][0]["challenge"], proposals[3][0]["challenge"])
        self.assertEqual(out["I"].split("\n")[-1], s.dump(proposals[0][0]))
        self.assertLessEqual(len(out["I"]), 4000)
        blocks = [b for b, t, _ in model.calls if t.startswith("Summarize")]
        self.assertEqual(sum("common_baseline" in b for b in blocks), 64)
        self.assertEqual(sum("PRIVATELOG" not in s.dump(b) for b in blocks), 16)
        # V 与 C 的分组输入只差轨迹，预测、竞争解释和理由完全相同。
        full = [b for b in blocks if "trial" in b and "common_baseline" not in b]
        self.assertEqual(len(full), 48)
        stripped = deepcopy(full[:16])
        for b in stripped:
            for row in b["observations"]:
                for runs in row["runs"].values():
                    for r in runs:
                        self.assertEqual(len(r), 2)
                        r.pop()
        self.assertCountEqual(stripped, full[32:])
        for block in stripped:
            self.assertIn("Test contrast", s.dump(block))
            self.assertEqual(
                sum("rival_prediction" in r for r in block["observations"]), 2
            )
        for block in blocks:
            if "common_baseline" in block:
                self.assertEqual(len(block["observations"]), 2)
                self.assertEqual(len(block["common_baseline"]), 8)
        replay = s.revise(challenge[::-1], initial, Model(), 402)
        self.assertEqual(out, replay)

    def test_reject_cross_source_mixed_team_or_holdout_before_calls(self):
        model = Model()
        initial = s.draft(panel(), model, 42)
        before = len(model.calls)
        for field, value in (("flow", 8), ("team", 4), ("source", "W"), ("state", 1)):
            records = panel(phase="C")
            records[0][field] = value
            with self.assertRaises(ValueError):
                s.revise(records, initial, model, 43)
        records = panel(phase="C")
        records[0]["rows"]["K"][1]["request"] = "different request"
        for batch in (
            records,
            records[1:],
            panel(team=4, phase="C"),
            panel("W", "C"),
            panel(),
        ):
            with self.assertRaises(ValueError):
                s.revise(batch, initial, model, 43)
        self.assertEqual(len(model.calls), before)

    def test_shuffle_preserves_whole_blocks_and_terminal_removes_logs(self):
        _, groups = s._groups(panel("W", "C", 4), "C")
        p = {"predictions": ["++" + str(i) for i in range(8)]}
        for group in groups:
            orig, _ = s._panel(group, False, False, p)
            moved, n = s._panel(group, False, True, p)
            short, _ = s._panel(group, True, False, p)
            self.assertEqual(n, 8)
            self.assertEqual(
                [r["request"] for r in orig], [r["request"] for r in moved]
            )
            self.assertEqual(
                [r["runs"] for r in orig[1:] + orig[:1]], [r["runs"] for r in moved]
            )
            self.assertNotIn("PRIVATELOG", s.dump(short))
            for case in group:
                request = s._request(case)
                case["rows"] = deepcopy(group[0]["rows"])
                for runs in case["rows"].values():
                    for row in runs:
                        row["request"] = request
            self.assertEqual(s._panel(group, False, True, p)[1], 0)

    def test_acquisition_is_blind_to_unpurchased_feedback(self):
        _, groups = s._groups(panel(phase="C"), "C")
        model = Model()
        probes = [s._probe(model, 2, {}, g) for g in groups]
        choices, common = s._select(groups, probes, 44)
        for indices in choices.values():
            self.assertTrue(all(len(set(x)) == 2 for x in indices))
        self.assertEqual(choices["a2"], [[6, 7]] * 16)
        self.assertEqual(choices["a3"], [[1, 3]] * 16)
        for g, pair in zip(groups, choices["a1"], strict=True):
            self.assertTrue(all(not g[j]["rows"]["D"][0]["ok"] for j in pair))

        def brief(k):
            return s._digest(
                Model(),
                5,
                groups,
                prior={},
                probes=probes,
                purchases=choices[k],
                shared=common,
            )

        before = brief("a3")
        changed = [r for g in groups for j, r in enumerate(g) if j not in (1, 3)]
        for case in changed:
            for arm in "DFRKA":
                for row in case["rows"][arm]:
                    row["trace"] = "UNKNOWN FUTURE"
                    if arm != "D":
                        row["ok"] = 1 - row["ok"]
        self.assertEqual((choices, common), s._select(groups, probes, 44))
        self.assertEqual(before, brief("a3"))

    def test_budget_clipping_and_failure(self):
        batch = panel("W", "C")
        for case in batch:
            for runs in case["rows"].values():
                for row in runs:
                    row.update(request="x" * 5000, trace="y" * 5000)
        model = Model()
        initial = s.draft(panel("W"), model, 3)
        count = len(model.calls)
        with self.assertRaisesRegex(ValueError, "distinct visible requests"):
            s.revise(batch, initial, model, 4)
        self.assertEqual(len(model.calls), count)
        for case in batch:
            for runs in case["rows"].values():
                for row in runs:
                    row["request"] = str(case["state"]) + row["request"]
        out = s.revise(batch, initial, model, 4)
        self.assertEqual(out["_stats"]["roots"], 192)

        def empty(*args):
            return ""

        initial = s.draft(panel(), empty, 3)
        out = s.revise(panel(phase="C"), initial, empty, 4)
        self.assertFalse(any(out[x] for x in (*"AVWXCI", *s.ACTIVE)))
        self.assertEqual(out["_stats"]["active"], 0)
        self.assertEqual(out["_stats"]["ok_n"], 0)

        def broken(*args):
            raise RuntimeError("service outage")

        with self.assertRaisesRegex(RuntimeError, "service outage"):
            s.draft(panel(), broken, 4)

    def test_blind_order_and_distinct_visible_mismatch(self):
        # 本地改编生成器提供同文请求。故意令所有反馈反转，检验排列完全不变。
        from . import worlds

        for src in "WR":
            for phase in "DC":
                batch = panel(src, phase)
                for case in batch:
                    spec = {
                        "src": src,
                        "module": phase,
                        "flow": case["flow"],
                        "obj": case["obj"],
                        "state": case["state"],
                    }
                    request = worlds.build(spec).request
                    for runs in case["rows"].values():
                        for r in runs:
                            r["request"] = request
                _, groups = s._groups(batch, phase)
                changed = deepcopy(batch)
                for case in changed:
                    for runs in case["rows"].values():
                        for r in runs:
                            r.update(trace="Other log", ok=1 - r["ok"], need=1, look=1)
                _, replay = s._groups(changed[::-1], phase)

                def order(g):
                    return [(r["flow"], r["obj"], r["state"]) for r in g]

                self.assertEqual(list(map(order, groups)), list(map(order, replay)))
                for f in {g[0]["flow"] for g in groups}:
                    states = [
                        [r["state"] for r in g] for g in groups if g[0]["flow"] == f
                    ]
                    for i in (1, 2, 3):
                        self.assertEqual(
                            sum(row.index(i) < row.index(i + 4) for row in states), 2
                        )
                for group in groups:
                    obs = {r["state"]: s._visible(r) for r in group}
                    for i in (1, 2, 3):
                        self.assertEqual(obs[i], obs[i + 4])
                    plan = s._mismatch(group)
                    self.assertEqual(sorted(plan), list(range(8)))
                    original, _ = s._panel(group, False, False)
                    displaced, n = s._panel(group, False, True)
                    self.assertEqual(n, 8)
                    for i, j in enumerate(plan):
                        self.assertNotEqual(
                            displaced[i]["request"], original[j]["request"]
                        )
                        self.assertEqual(displaced[i]["runs"], original[j]["runs"])

    def test_competing_predictions_blind_counts_and_projection(self):
        group = s._groups(panel(phase="C"), "C")[1][0]
        prior = {"policy": "Compare first."}
        # A beats ordinary on both measures, so the realized pair of signs is ++.
        for rec in group:
            for row in rec["rows"]["D"]:
                row.update(look=0, ok=0)
        probe = {
            "predictions": ["++0", "--0", "+00", "++0"] + ["000"] * 4,
            "pair": [0, 1],
            "alternative": ["--", "++"],
            "reason": "Check both",
        }
        second = dict(probe, pair=[2, 3], alternative=["0+", "--"])
        group[3]["rows"]["A"][1]["bad"] = 1
        stats = s._score([group, group], [probe, second], prior)
        self.assertEqual(
            [stats["contrast_" + k] for k in ("n", "win", "loss", "tie", "unknown")],
            [4, 1, 1, 1, 1],
        )
        same = dict(probe, alternative=["++", "++"])
        self.assertEqual(s._score([group], [same], prior)["contrast_n"], 1)
        model = Model()
        s._digest(model, 55, [group], probes=[probe], prior=prior, purchases=[[1, 7]])
        block = model.calls[0][0]["observations"]
        self.assertEqual(block[0]["prediction"], "--")
        self.assertEqual(block[0]["rival_prediction"], "++")
        self.assertNotIn("rival_prediction", block[1])
        self.assertNotIn("Check both", s.dump(block))
        self.assertNotIn(s._request(group[0]), s.dump(block))

    def test_nonempty_model_interface_and_call_budget(self):
        from . import programs

        model = Model()

        class Engines:
            def __init__(self):
                self.large = self

            def generate(self, messages, seed, max_new_tokens, **kwargs):
                text = model(
                    9,
                    messages[0]["content"],
                    messages[1]["content"],
                    seed,
                    max_new_tokens,
                )
                return {
                    "finish_reason": "eos",
                    "text": text,
                    "prompt_ids": [1, 2],
                    "generated_ids": [3],
                }

        job = {"src": "R", "module": "draft", "router": 9}
        d = panel()
        initial, cost = programs.execute(job, {"records": d}, Engines(), None)
        self.assertEqual(cost, {"calls": 18, "prompt": 36, "generated": 18, "cut": 0})
        self.assertTrue(initial["A"] and initial["discovery"])
        job["module"] = "revise"
        n = len(model.calls)
        out, cost = programs.execute(
            job,
            {"discovery": d, "initial": initial, "records": panel(phase="C")},
            Engines(),
            None,
        )
        self.assertEqual(cost["calls"], len(model.calls) - n)
        self.assertEqual(cost["prompt"], 2 * cost["calls"])
        self.assertTrue(all(out[a] for a in "AVWXCI"))
        self.assertEqual(out["_stats"]["X_distinct"], 128)

    def test_generated_text_is_not_code(self):
        for text in (
            '{"policy":"<script>"}',
            '{"policy":"Use account 1."}',
            "[]",
            "not a proposal",
            '{"policy":"x","policy":"y"}',
        ):
            out = s._plan(lambda *args, text=text: text, 10, {}, "")
            self.assertEqual(out["policy"], "")


if __name__ == "__main__":
    unittest.main()
