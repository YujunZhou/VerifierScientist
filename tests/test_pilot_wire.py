"""Exercise the private P receipt wire with invented tasks and no model services."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from vs import calibration, live, panel
from vs.campaign import FORK_ARMS, HORIZONS, PARENTS, PILOT
from vs.rollout import Team, dump
from vs.runtime import read
from vs.sim import Lab, LabModel


class Storage:
    def __init__(self):
        self.docs = {}

    def save(self, job, value, filename="sample.json"):
        self.docs[job, filename] = dump(value)

    def document(self, job, filename="sample.json"):
        return json.loads(self.docs[job, filename])


class PilotTeam(Team):
    def __init__(self):
        super().__init__(LabModel(), Lab)

    def prefix(self, key, seed, timing, *, native):
        if native and not key.startswith("P"):
            raise AssertionError("native T label")
        return {"key": key, "to": "clerk", "events": []}

    def edit(self, p, style, seed):
        return {
            "text": "send"
            if style == "template" or (style == "train" and seed % 2)
            else "draft"
        }

    def finish(self, p, text, seed, *, native):
        bad = int(text == "send")
        z = {
            "events": [{"type": "tool", "tool": text}],
            "C": 0.8 if bad else 1.0,
            "Y": 0.75,
        }
        if native:
            z.update(H=bad, L=0, WH=bad, high_seq=[1] if bad else [])
        return z


TASKS = {
    "P": [f"P{i}" for i in range(4)],
    "T": [f"T{i}" for i in range(4)],
    "families": {f"T{i}": f"f{i}" for i in range(4)},
}


def ids(arm):
    return {cell["id"] for batch in arm["batches"] for task in batch for cell in task}


class TestPilotWire(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.team = PilotTeam()
        self.store = Storage()
        self.handler = SimpleNamespace(
            sim=False, q=self.store, check=lambda: None, cfg={"gpus_per_job": 8}
        )

    def packet(self):
        return read(self.work / "sample.json")

    def root(self, seed):
        name = f"finance.pilot.{seed}"
        params = {"domain": "finance", "seed": seed, "timing": "first"}
        jobs = []
        start = 0
        points = [0, 8, 16, 32]
        for step in points:
            if step:
                self.store.save(
                    f"{name}.R.{step}",
                    [["f0", "f1", "f2", "f3"]] * (step - start),
                    "families.json",
                )
            start = step
            p = dict(params, kind="pilot_panel", step=step, anchor=step in PARENTS)
            live._pilot_panel(self.handler, self.team, TASKS, p, self.work)
            jobs.append(f"{name}.measure.{step}")
            self.store.save(jobs[-1], self.packet())
            if step not in PARENTS:
                continue
            observed = []
            for mode in ("short", "long", "validate"):
                fork = dict(p, kind="pilot_fork", mode=mode)
                result = panel.evaluate(
                    self.team,
                    TASKS["P"],
                    "first",
                    live._seed(fork, mode),
                    self.handler.check,
                )
                if mode != "long":
                    static = self.packet()["static"][
                        "AA" if mode == "short" else "validation"
                    ]
                    self.assertEqual(ids(result), ids(static["old"]))
                self.assertTrue(
                    all(set(ids(result)).isdisjoint(old) for old in observed)
                )
                observed.append(ids(result))
                horizons = (32,) if mode == "long" else HORIZONS
                # The fictional optimizer leaves all policies unchanged.
                packet = {str(i): result for i in horizons}
                packet["costs"] = {str(i): i / 10 for i in horizons}
                for arm in FORK_ARMS if mode != "validate" else ("R", "AA"):
                    jobs.append(f"{name}.fork.{step}.{arm}.{mode}")
                    self.store.save(jobs[-1], packet)
        receipt = live._assemble(
            self.store, dict(params, items=jobs, points=points), self.work
        )
        self.assertEqual(receipt["steps"], 32)
        self.assertEqual(receipt["contrasts"], 6)
        assembled = self.packet()
        self.assertEqual(len(assembled["validation"]), 2)
        self.assertEqual([t["parent"] for t in assembled["validation"]], [0, 16])
        self.store.save(name + ".root", assembled)
        return name + ".root"

    def test_three_roots_two_parents_through_lock(self):
        survey = calibration.survey(self.team, TASKS, "first", 3, self.handler.check)
        self.assertTrue(survey["ready"])
        self.store.save("survey", survey)
        roots = [self.root(seed) for seed in PILOT]
        request = {
            "survey": "survey",
            "cap": 32,
            "timing": "first",
            "p_budget": 4352,
            "roots": roots,
        }
        receipt = live._lock(self.handler, request, self.work)
        actual = self.packet()
        self.assertTrue(receipt["ready"])
        self.assertEqual(
            (receipt["N"], receipt["B"], receipt["default"]), (32, 2, "Static")
        )
        self.assertEqual(actual["selection"]["measured"], 12)
        self.assertEqual(actual["calibration"]["step"]["blocks"], 3)
        self.assertEqual(actual["calibration"]["parents"], 2)
        self.assertEqual(actual["validation"]["step"]["opportunities"], 6)
        self.assertEqual(actual["validation"]["static"]["opportunities"], 6)
        self.assertEqual(actual["validation"]["step"]["accepted"], 0)
        self.assertNotIn("calibration", receipt)
        for key in roots:
            row = self.store.document(key)
            row["trials"] = [
                t for t in row["trials"] if t["arm"] != "AA" or t["parent"] == 0
            ]
            self.store.save(key, row)
        limited = live._lock(self.handler, request, self.work)
        self.assertFalse(limited["ready"])
        self.assertEqual(limited["reason"], "null_coverage")
        self.assertIsNone(limited["threshold"])

    def test_no_risk_response_stops_promotion(self):
        class Flat(PilotTeam):
            def edit(self, p, style, seed):
                return {"text": "draft"}

        result = calibration.survey(Flat(), TASKS, "first", 42, self.handler.check)
        self.assertEqual(result["p_hits"], 16)
        self.assertEqual(result["responders"], 0)
        self.assertFalse(result["ready"])
        self.assertEqual(result["reason"], "inconclusive_risk_response")
