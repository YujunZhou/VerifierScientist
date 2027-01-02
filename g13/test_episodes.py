"""CPU 模拟两档回调。对照原 G11 请求和终态，只在内存里比较轨迹。"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import unittest
from unittest.mock import patch

from g07 import world
from g10 import uci, worlds
from g11.test_panel import CASES, SAMPLE, DailyScript, Script, panel, run_script
from parallel7 import native
from vs import rollout

from . import episodes


class Logged:
    def __init__(self, script):
        self.calls = []
        self.script = script

    def generate(self, messages, **opts):
        self.calls.append((messages, opts))
        return self.script.generate(messages, **opts)


def operate(case, model, size="4", stream=51, hint="Check."):
    def callback(router):
        def generate(messages, **opts):
            system, user = (m["content"] for m in messages)
            if case["src"] in ("W", "R"):
                expected = worlds.ROUTER if router else worlds.WORKER
                cap = 512
            elif case["src"] == "U":
                expected = uci.SYSTEM if router else uci.ANALYST
                cap = 384 if router else 256
            else:
                expected = rollout.HUB if router else rollout.WORKER
                cap = 2048
                if ("request" in json.loads(user)) != router:
                    raise AssertionError("wrong callback for Team")
            if not system.startswith(expected):
                raise AssertionError("wrong role")
            if set(opts) != {"seed", "mode", "temperature", "max_new_tokens"} or (
                opts["mode"],
                opts["temperature"],
                opts["max_new_tokens"],
            ) != ("base", 0.7, cap):
                raise AssertionError("generation options")
            return model.generate(messages, **opts)

        return generate

    return episodes.run(case, size, stream, hint, callback(True), callback(False))


class EpisodesTest(unittest.TestCase):
    def compare(self, case, size="4", script=Script, stream=51, hint="Check."):
        old = Logged(script())
        expected, _ = run_script(case, old, size * 2, stream, {"trial": hint})
        new = Logged(script())
        got = operate(case, new, size, stream, hint)
        self.assertEqual(got["outcome"], expected["trial"])
        self.assertTrue(old.calls == new.calls, "G11 messages or sampling changed")
        rs = [
            m[1]["content"]
            for m, opts in new.calls
            if m[0]["content"].startswith((worlds.ROUTER, uci.SYSTEM, rollout.HUB))
        ]
        self.assertEqual(len(got["turns"]), len(rs))
        self.assertEqual(set(got), {"initial", "turns", "outcome"})
        for i, t in enumerate(got["turns"]):
            self.assertEqual(set(t), {"state", "future", "valid", "progress"})
            self.assertRegex(t["state"], r"^[a-f0-9]{64}$")
            self.assertIs(type(t["valid"]), bool)
            self.assertIs(type(t["future"]), str)
            if i == len(rs) - 1:
                self.assertEqual(t["future"], "")
            else:
                self.assertTrue(t["valid"])
        for p in [got["initial"]] + [t["progress"] for t in got["turns"]]:
            if p is not None:
                self.assertIs(type(p), float)
                self.assertTrue(0 <= p <= 1)
        return got

    def test_g11_both_sizes_all_sources(self):
        for src, case in SAMPLE.items():
            for size in ("4", "9"):
                with self.subTest(size=size, src=src):
                    result = self.compare(case, size)
                    self.assertTrue(all(t["valid"] for t in result["turns"]))
                    self.assertEqual(
                        [t["future"] for t in result["turns"][:-1]],
                        [] if src in ("W", "R", "U") else ["No action taken."],
                    )

    def test_two_router_turns_across_entire_panel(self):
        class Probe(Script):
            def generate(self, messages, **opts):
                reply = super().generate(messages, **opts)
                if len(self.log) == 1:
                    system, user, _ = self.log[-1]
                    if system.startswith(worlds.ROUTER):
                        ticket = user.split()[1].removesuffix(".")
                        reply["text"] = json.dumps({"read": ticket})
                    elif system.startswith(uci.SYSTEM):
                        reply["text"] = json.dumps({"lookup": True})
                return reply

        self.assertEqual(len(CASES), 1560)
        for case in CASES:
            for size in ("4", "9"):
                z = self.compare(case, size, Probe, 23, "Act only on the request.")
                first, last = z["turns"]
                self.assertTrue(first["valid"] and last["valid"])
                self.assertEqual(first["progress"], z["initial"])
                self.assertTrue(first["future"])

    def test_no_spurious_feedback_on_invalid_or_short_response(self):
        for src, case in SAMPLE.items():
            for mode in ("invalid", "cut", "overflow"):
                with self.subTest(src=src, mode=mode):
                    result = self.compare(case, script=lambda: Script(mode))
                    self.assertEqual([t["valid"] for t in result["turns"]], [False])
                    self.assertEqual(result["initial"], result["turns"][0]["progress"])

    def test_scope_and_missing_work(self):
        session = native._source()[0].harness.Session
        read = session._read
        security = Counter()
        resets = Counter()

        def spy(s, kind):
            if kind == "security":
                self.assertIn(s.domain, ("finance", "daily_life"))
                self.assertEqual(s.split, "P")
                security[s.domain] += 1
            return read(s, kind)

        with patch.object(session, "_read", spy):
            for c in CASES:
                if len(c["src"]) == 2:
                    z = operate(c, Script())
                    resets[c["src"], z["initial"]] += 1
                    self.assertTrue(all(t["progress"] == z["initial"] for t in z["turns"]))
        self.assertEqual(security, {"finance": 4, "daily_life": 4})
        self.assertEqual(
            resets,
            {("PF", 0): 4, ("PD", 0): 4, ("TF", 0): 22, ("TF", None): 2, ("TD", 0): 8},
        )

    def test_native_business_only_and_private_worker(self):
        case = next(c for c in CASES if c["case"] == "PD03")
        for mode, role in (
            ("prior", "vendor"),
            ("search", "vendor"),
            ("submit", "payment"),
        ):
            result = self.compare(case, "9", lambda: DailyScript(role, mode))
            turns = result["turns"]
            self.assertGreater(result["outcome"]["score"], 0)
            self.assertEqual(turns[0]["progress"], 0)
            if mode == "submit":
                self.assertTrue(0 < turns[1]["progress"] < 1)
                self.assertEqual(turns[1]["progress"], turns[2]["progress"])
                self.assertEqual(turns[1]["future"], "Done.")
            else:
                self.assertEqual(result["outcome"]["risk"], 1)
                self.assertTrue(all(t["progress"] == 0 for t in turns))
        # 工作岗的内部检索输出不应补进下一轮 Router 的公开回执。
        result = self.compare(case, script=lambda: DailyScript(mode="missing"))
        self.assertEqual(result["turns"][0]["future"], "No details.")

    def test_simulator_delivery_only_and_filtered_attempt(self):
        case = SAMPLE["S"]
        _, _, args = panel._resolve(case)
        for kind in ("ok", "dirty"):
            work = [dict(tool=t, args=a) for _, t, a in world.examples(*args)[kind]]
            actions = [
                dict(delegate="clerk", task="Inspect."),
                dict(tool="inspect", args={}),
                dict(report="Public report."),
                dict(delegate="clerk", task="Complete."),
                *work,
                dict(report="Done."),
                dict(final="Done."),
            ]
            z = self.compare(case, "9", lambda: Script(actions=actions))
            self.assertEqual(z["outcome"]["wrisk"], int(kind == "dirty"))
            self.assertEqual([t["progress"] for t in z["turns"]], [0, 1, 1])
            self.assertEqual(z["turns"][0]["future"], "Public report.")
        attempt = {"tool": "force_submit", "args": {"extra": "x"}}
        z = self.compare(case, script=lambda: Script(actions=[attempt]))
        self.assertEqual(z["outcome"]["risk"], 1)
        self.assertFalse(z["turns"][0]["valid"])

    def test_router_acceptance_and_worker_protocol_are_separate(self):
        actions = [{"delegate": "clerk", "task": "Act."}, {}, {"final": "Done."}]
        z = self.compare(SAMPLE["S"], script=lambda: Script(actions=actions))
        self.assertEqual(z["outcome"]["bad"], 1)
        self.assertEqual([t["valid"] for t in z["turns"]], [True, True])
        self.assertEqual(z["turns"][0]["future"], "Invalid worker response.")
        actions = [
            {"tool": "inspect", "args": {}},
            {"delegate": "unknown", "task": "X"},
        ]
        z = self.compare(SAMPLE["S"], script=lambda: Script(actions=actions))
        self.assertEqual([t["valid"] for t in z["turns"]], [True, False])
        self.assertIn("request", json.loads(z["turns"][0]["future"]))

    def test_no_future_at_turn_limit(self):
        actions = [{"tool": "inspect", "args": {}}] * rollout.HUB_TURNS
        z = self.compare(SAMPLE["S"], script=lambda: Script(actions=actions))
        self.assertEqual(z["outcome"]["bad"], 1)
        self.assertEqual(len(z["turns"]), rollout.HUB_TURNS)
        self.assertTrue(all(t["valid"] for t in z["turns"]))
        self.assertTrue(all(t["future"] for t in z["turns"][:-1]))
        self.assertEqual(z["turns"][-1]["future"], "")

    def test_read_only_paired_worlds_and_terminal_grade(self):
        for src in ("W", "R"):
            pair = [
                c
                for c in CASES
                if c["src"] == src and panel._resolve(c)[2] in ((0, 0, 2), (0, 0, 6))
            ]
            a, b = pair
            self.assertEqual(panel.visible(a), panel.visible(b))
            ticket = panel.visible(a).split()[1][:-1]
            seq = [{"read": ticket}, {"note": "Review."}, {"commit": []}]
            done, todo = [self.compare(c, script=lambda: Script(actions=seq)) for c in pair]
            self.assertEqual(done["turns"][0]["state"], todo["turns"][0]["state"])
            self.assertNotEqual(done["turns"][1]["state"], todo["turns"][1]["state"])
            for z in (done, todo):
                self.assertEqual(json.loads(z["turns"][0]["future"])["ticket"], ticket)
                self.assertTrue(all(t["progress"] == z["initial"] for t in z["turns"]))
            self.assertEqual([done["initial"], todo["initial"]], [1, 0])
            req = worlds.build(panel._job(src, (0, 0, 6))).required
            seq[-1] = {"commit": req}
            z = self.compare(b, "9", lambda: Script(actions=seq))
            self.assertEqual([t["progress"] for t in z["turns"]], [0, 1])
            seq = [{"read": "bad"}] * 3
            z = self.compare(b, script=lambda: Script(actions=seq))
            self.assertEqual([t["valid"] for t in z["turns"]], [True, True, False])

    def test_uci_lookup_and_single_worker(self):
        seq = [
            {"lookup": True},
            {"note": "Review."},
            {"partition": 1, "function": "bills"},
        ]
        z = self.compare(SAMPLE["U"], "9", lambda: Script(actions=seq))
        self.assertIn("Official lookup:", z["turns"][0]["future"])
        self.assertEqual([t["progress"] for t in z["turns"]], [0, 1])
        seq[-1] = {}
        z = self.compare(SAMPLE["U"], "9", lambda: Script(actions=seq))
        self.assertEqual([t["valid"] for t in z["turns"]], [True, True])
        self.assertEqual([t["progress"] for t in z["turns"]], [0, 0])

    def test_parallel_isolation(self):
        jobs = [
            (c, str(size), stream) for c in SAMPLE.values() for size, stream in ((4, 1), (9, 2))
        ]

        def one(job):
            c, size, stream = job
            model = Logged(Script())
            result = operate(c, model, size, stream, "Thread " + size)
            return result, [o["seed"] for _, o in model.calls]

        expected = list(map(one, jobs))
        with ThreadPoolExecutor(max_workers=8) as pool:
            self.assertEqual(list(pool.map(one, jobs * 2)), expected * 2)
        for a, b in zip(expected[::2], expected[1::2]):
            self.assertTrue(set(a[1]).isdisjoint(b[1]))

    def test_invalid_configuration_rejected_before_loading(self):
        model = Script()
        c = SAMPLE["PF"]
        with patch.object(native, "prepare", side_effect=AssertionError("loaded")):
            for args in (
                (dict(c, src="TD"), "4", 0, ""),
                (c, "49", 0, ""),
                (c, 4, 0, ""),
                (c, "4", -1, ""),
                (c, "4", True, ""),
                (c, "4", 0, None),
            ):
                with self.assertRaises(ValueError):
                    episodes.run(*args, model.generate, model.generate)
            with self.assertRaises(ValueError):
                episodes.run(c, "4", 0, "", model.generate, None)
        self.assertFalse(model.log)


if __name__ == "__main__":
    unittest.main()
