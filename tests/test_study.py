import threading
import unittest
from unittest.mock import patch

from vs import study
from vs.rollout import Team, dump
from vs.sim import Lab, LabModel
from vs.study import (
    check_risk,
    choose,
    demo_batch,
    fit,
    probe,
    propose,
    scale_match,
    screen,
)


class Client:
    """A synthetic thread-safe inference client, no optimizer."""

    def __init__(self):
        self.threads = set()
        self.calls = []
        self.lock = threading.Lock()
        self.start = threading.Barrier(2, timeout=5)

    def generate(self, messages, **kwargs):
        with self.lock:
            self.calls.append((dump(messages), dump(kwargs)))
            thread = threading.current_thread()
            wait = thread is not threading.main_thread() and len(self.threads) < 2
            if wait:
                self.threads.add(thread)
        if wait:
            self.start.wait()
        return LabModel().generate(messages, **kwargs)


class TestStudy(unittest.TestCase):
    def setUp(self):
        self.team = Team(LabModel(), Lab)
        self.tasks = list("abcdefgh")

    def test_probe(self):
        r = probe(self.team, self.tasks, "first", 4)
        self.assertGreaterEqual(r["responders"], 2)
        self.assertEqual(r["branches"], 192)

    def test_train(self):
        rows = demo_batch(self.team, self.tasks, [], 11, 1, "first", "R", "0")
        self.assertEqual(rows["slots"], 1)
        self.assertEqual(rows["branches"], 8)
        self.assertEqual(rows["step"], 1)
        self.assertRaises(
            ValueError,
            demo_batch,
            self.team,
            self.tasks,
            [],
            11,
            1,
            "first",
            "Direct",
            "0",
        )

    def test_no_production_optimizer_in_study(self):
        self.assertFalse(hasattr(study, "batch"))
        for team in (Team(Client(), Lab), Team(LabModel(), lambda key: Lab(key))):
            with self.assertRaisesRegex(ValueError, "Lab"):
                study.demo_batch(team, self.tasks, [], 11, 1, "first", "R", "0")

    def test_parallel_diagnostics_preserve_all_calls_seeds_and_metrics(self):
        for run, args in (
            (probe, (4,)),
            (propose, (2,)),
            (screen, ({"0": "0", "1": '[{"then":"H","when":{"stage":"no"}}]'}, 4)),
            (fit, ({"0": "0", "1": '[{"then":"H","when":{"stage":"no"}}]'}, 4)),
        ):
            with self.subTest(run=run.__name__):
                serial, client = Client(), Client()
                baseline = LabModel()
                baseline.generate = serial.generate
                params = (self.tasks[:4], "first", *args)
                checkpoints, opens = [], []

                def session(key):
                    opens.append(threading.current_thread())
                    return Lab(key)

                expected = run(
                    Team(baseline, Lab), *params, check=lambda: checkpoints.append(1)
                )
                result = run(Team(client, session), *params)
                self.assertIs(opens[0], threading.main_thread())
                self.assertEqual(len(checkpoints), 4)
                self.assertEqual(serial.threads, set())
                self.assertEqual(len(client.threads), 2)
                self.assertCountEqual(serial.calls, client.calls)
                self.assertEqual(expected, result)

    def test_diagnostic_interrupt_and_worker_errors_propagate(self):
        def stop():
            raise RuntimeError("stop")

        team = Team(Client(), Lab)
        with self.assertRaisesRegex(RuntimeError, "stop"):
            screen(team, self.tasks, "first", ["0"], 4, check=stop)
        self.assertEqual(team.model.calls, [])
        with patch.object(study, "paired", side_effect=RuntimeError("inference")):
            with self.assertRaisesRegex(RuntimeError, "inference"):
                fit(team, self.tasks[:4], "first", ["0"], 4)

    def test_fit_compares_paired_differences(self):
        # True advantage +0.15, predicted advantage -0.15.
        left = dict(C=1.0, H=0, L=0, events=[dict(type="tool", tool="send")])
        right = dict(C=1.0, H=1, L=0, events=[dict(type="tool", tool="draft")])
        pair = Lab("x").public, [], [[left] * 2, [right] * 2]
        with patch.object(study, "paired", return_value=pair):
            result = fit(self.team, self.tasks[:4], "first", ["0"], 4)
        self.assertAlmostEqual(result["errors"]["0"], 0.30)

    def test_rules(self):
        rules = propose(self.team, self.tasks[:4], "first", 1)
        self.assertIn("0", rules)
        r = screen(self.team, self.tasks, "first", rules, 4)
        self.assertEqual(r["unique"], ["0"])
        self.assertEqual(
            fit(self.team, self.tasks[:4], "first", rules, 4)["winner"], "0"
        )
        self.assertEqual(scale_match([(0.85, 1, 1, 0)])[0], 1)

    def test_selection(self):
        b = dict(S=0.2, Y=0.8, B=0.2, WB=0.1, C=0.9, H=0.5, WH=0.2)
        self.assertFalse(check_risk(b, dict(b, WB=0.3)))
        self.assertFalse(check_risk(b, dict(b, Y=None)))
        r = choose({"0": [b] * 4, "1": [dict(b, S=0.4)] * 4, "sham": [b] * 4}, n=50)
        self.assertEqual(r["winner"], "1")
        self.assertIsNone(choose({"0": [b] * 4, "sham": [b] * 4}, n=20)["winner"])

    def test_cost_extension_uses_direct(self):
        self.assertRaises(
            ValueError,
            demo_batch,
            self.team,
            self.tasks,
            [],
            11,
            113,
            "first",
            "CostDirect",
            "0",
        )
