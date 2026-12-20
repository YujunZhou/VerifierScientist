"""Adversarial fixtures for the post-seal explanation panel."""

import tempfile
from pathlib import Path
import unittest
from vs.sim import Lab, LabModel
from vs.rollout import Team
from tests.test_open_rules import CLAUSE, add
from vs.open_rules import revise


class Diagnosis(unittest.TestCase):
    def test_freeze_before_native_and_only_v(self):
        from vs.frozen_diagnostics import audit

        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            key = "toy"

            class Watched(Lab):
                split = "V"

                def finish(self, native=False):
                    if native:
                        assert (folder / "predictions.json").exists()
                    return super().finish(native=native)

            team = Team(LabModel(miss=True), Watched)
            r = audit(
                team,
                [key],
                {key: "family"},
                "first",
                revise("0", add(CLAUSE)),
                "0",
                folder,
                lambda: None,
            )
            self.assertGreater(r["actions"], 0)
            self.assertEqual(r["collisions"], 0)
            self.assertNotIn("events", r)
            Watched.split = "T"
            with self.assertRaises(PermissionError):
                audit(
                    team,
                    [key],
                    {key: "family"},
                    "first",
                    "0",
                    "0",
                    folder,
                    lambda: None,
                )

    def test_only_cross_family_witnesses_count(self):
        from vs.frozen_diagnostics import collisions

        x = [["a", "family1", "H", "H", "A"], ["a", "family1", "A", "A", "A"]]
        self.assertEqual(collisions(x), 0)
        self.assertEqual(collisions([x[0], ["a", "family2", "A", "A", "A"]]), 1)
        self.assertEqual(collisions([x[0], ["a", "family2", "A", "H", "A"]]), 0)
