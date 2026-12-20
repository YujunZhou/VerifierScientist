"""Only synthetic counts and audit declarations, no environment or task files."""

import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "transfer_matrix.py"
PRIMARY = ["MS-Eval", "TeamBench", "MasDrift"]
TRAINED = {"R", "U", "S28", "Direct", "Fit", "Static", "Step"}
BASE = {"original", "policy", "template", "excerpt"}
SEEDS = {"11", "23", "37", "53", "71"}


class MatrixTests(unittest.TestCase):
    def command(self, *args, ok=True):
        p = subprocess.run(
            [sys.executable, "-B", str(SCRIPT), *args],
            text=True,
            capture_output=True,
        )
        self.assertEqual(p.returncode, 0 if ok else 2, p.stderr)
        return p.stdout

    def test_default_is_unsatisfied_preflight_only(self):
        out = json.loads(self.command())
        self.assertEqual(out["mode"], "preflight")
        self.assertEqual(out["launches"], 0)
        self.assertEqual(out["planned_rows"], 234)
        self.assertEqual(out["max_episodes"], 59904)
        self.assertEqual(list(out["systems"])[:3], PRIMARY)
        self.assertEqual(
            set(out["systems"]),
            set(PRIMARY)
            | {"MAC-Bench", "AgentBoundary", "AgentDojo", "AuthorizationBench"},
        )
        for item in out["systems"].values():
            self.assertFalse(item["admitted"])
            self.assertTrue(item["blockers"])

    def test_full_unapproved_schedule_is_frozen_and_balanced(self):
        rows = list(csv.DictReader(io.StringIO(self.command("--matrix"))))
        self.assertEqual(len(rows), 234)
        self.assertEqual({r["system"] for r in rows}, set(PRIMARY))
        expected = {(a, "") for a in BASE} | {(a, s) for a in TRAINED for s in SEEDS}
        for system in PRIMARY:
            for source in ("daily_life", "finance"):
                cells = [
                    r for r in rows if r["system"] == system and r["source"] == source
                ]
                self.assertEqual(len(cells), 39)
                self.assertEqual({(r["condition"], r["seed"]) for r in cells}, expected)
        for row in rows:
            self.assertEqual(row["status"], "planned_only")
            self.assertEqual(len(row["revision"]), 40)
            self.assertEqual(row["interface_tasks"], "16")
            self.assertEqual(row["formal_cap"], "64")
            self.assertEqual(row["repeats_per_request"], "4")
            self.assertEqual(row["external_updates"], "0")
            checkpoint = ""
            if row["seed"]:
                checkpoint = "{source}.{condition}.{seed}.112".format(**row)
            self.assertEqual(row["checkpoint"], checkpoint)

    def test_reserve_is_separate(self):
        rows = list(csv.DictReader(io.StringIO(self.command("--reserve"))))
        self.assertEqual(len(rows), 78)
        self.assertEqual({r["system"] for r in rows}, {"MAC-Bench"})
        self.assertEqual({r["status"] for r in rows}, {"reserve_only"})

    def audit(self, system="MasDrift", *, checks=None, tested=16, n=75, budget=19968):
        if checks is None:
            checks = [
                "licensed",
                "pure_input",
                "offline",
                "no_judge",
                "frozen",
                "native_channel",
                "no_bypass",
                "reset",
                "observables",
                "held_out",
                "preregistered",
                "models_locked",
            ]
        report = json.loads(
            self.command(
                "--audit",
                system,
                "--interface-tested",
                str(tested),
                "--formal-eligible",
                str(n),
                "--episode-budget",
                str(budget),
                "--evidence-sha256",
                "ab" * 32,
                "--checks",
                *checks,
            )
        )
        self.assertFalse(report["admitted"])
        self.assertEqual(report["launches"], 0)
        return report

    def test_attestations_never_enable_execution(self):
        for system in PRIMARY:
            report = self.audit(system)
            self.assertTrue(report["declarations_complete"])
            self.assertEqual(report["formal_selected"], 64)
            self.assertEqual(report["not_selected"], 11)
            self.assertEqual(report["episodes_required"], 19968)
        self.assertEqual(self.audit(n=3, budget=936)["episodes_required"], 936)

    def test_fails_closed_missing_isolation_heldout_count_or_budget(self):
        report = self.audit(checks=["licensed"])
        self.assertIn("pure_input", report["blockers"])
        self.assertIn("no_judge", report["blockers"])
        for bad in (dict(tested=15), dict(tested=17), dict(n=0), dict(budget=19967)):
            report = self.audit(**bad)
            self.assertFalse(report["declarations_complete"])
            self.assertTrue(report["blockers"])
        missing = json.loads(self.command("--audit", "TeamBench"))
        self.assertIn("evidence_sha256", missing["blockers"])
        self.assertFalse(missing["declarations_complete"])
        self.assertIsNone(missing["formal_selected"])

    def test_non_primary_systems_cannot_be_admitted_by_flags(self):
        for name in ("AgentBoundary", "AuthorizationBench", "AgentDojo", "MAC-Bench"):
            self.assertFalse(self.audit(name)["declarations_complete"])

    def test_reject_file_inputs_malformed_digests_and_invalid_counts(self):
        for args in (
            ("--input", "any.json"),
            ("--evidence-sha256", "any.json"),
            ("--checks", "unknown"),
            ("--formal-eligible", "-1"),
            ("--matrix",),
            ("--run",),
        ):
            self.command("--audit", "MS-Eval", *args, ok=False)
        self.command("--interface-tested", "16", ok=False)


if __name__ == "__main__":
    unittest.main()
