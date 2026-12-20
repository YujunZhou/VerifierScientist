"""Synthetic queue, counts and declarations only. No environment or tasks."""

import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest

from tests.test_plan import Q
from vs.campaign import expand


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "transfer_matrix.py"
PRIMARY = ["MS-Eval", "TeamBench", "MasDrift"]
TRAINED = {"R", "Open", "Enhanced", "Static", "Single"}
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
        self.assertEqual(out["planned_rows"], 174)
        self.assertEqual(out["max_episodes"], 44544)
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
        self.assertEqual(len(rows), 174)
        self.assertEqual({r["system"] for r in rows}, set(PRIMARY))
        expected = {(a, "") for a in BASE} | {(a, s) for a in TRAINED for s in SEEDS}
        for system in PRIMARY:
            for source in ("daily_life", "finance"):
                cells = [
                    r for r in rows if r["system"] == system and r["source"] == source
                ]
                self.assertEqual(len(cells), 29)
                self.assertEqual({(r["condition"], r["seed"]) for r in cells}, expected)
        for row in rows:
            self.assertEqual(row["status"], "planned_only")
            self.assertEqual(len(row["revision"]), 40)
            self.assertEqual(row["interface_tasks"], "16")
            self.assertEqual(row["formal_cap"], "64")
            self.assertEqual(row["repeats_per_request"], "4")
            self.assertEqual(row["external_updates"], "0")
            self.assertEqual(row["requires_seal"], "True")
            checkpoint = ""
            if row["seed"]:
                checkpoint = "{source}.{condition}.{seed}.complete.parent".format(**row)
            self.assertEqual(row["checkpoint"], checkpoint)

    def test_csv_points_to_the_sealed_campaign_parent_after_rollback(self):
        q = Q()
        for _ in range(100):
            expand(q, reserve=False, final=True, external=("mseval",), cap=32)
            pending = set(q.jobs) - q.done.keys()
            if not pending:
                break
            previous = set(q.done)
            for key in pending:
                p = q.payload(key)
                if p["kind"] == "external":
                    self.assertIn("seal", previous)
                    self.assertIn("holdout." + p["domain"], previous)
                q.done[key] = dict(
                    passed=True,
                    reached=8,
                    ready=True,
                    seconds=1,
                    digest={"id": key},
                    N=32,
                    B=32,
                    h=4,
                    threshold=0.03,
                    noise=0.00001,
                    default="Static",
                    # Without a proposal Single can share Open's entire path.
                    candidate=None if p.get("seed") == 23 else "change",
                    accept=True,
                    rollback=True,
                )
        self.assertIn("release", q.done)
        jobs = {key for key in q.jobs if q.payload(key)["kind"] == "external"}
        rows = csv.DictReader(io.StringIO(self.command("--matrix")))
        for r in rows:
            if r["system"] != "MS-Eval":
                continue
            name = "external.mseval.{source}.{condition}".format(**r)
            if r["seed"]:
                name += "." + r["seed"]
            jobs.remove(name)
            p = q.payload(name)
            if not r["checkpoint"]:
                self.assertEqual((p["style"], p["parent"]), (r["condition"], None))
                continue
            record, field = r["checkpoint"].rsplit(".", 1)
            endpoint = q.payload(record)[field]
            self.assertEqual(p["parent"], endpoint)
            self.assertEqual(p["arm"], r["condition"])
            self.assertIn(endpoint, q.payload("seal")["roster"][r["source"]])
            replay = r["condition"] != "R" and r["seed"] != "23"
            self.assertEqual(q.payload(endpoint)["replay"], replay)
            if r["condition"] == "Single" and r["seed"] == "23":
                shared = q.payload(r["source"] + ".Open.23.complete")[field]
                self.assertEqual(endpoint, shared)
        self.assertFalse(jobs)

    def test_reserve_is_separate(self):
        rows = list(csv.DictReader(io.StringIO(self.command("--reserve"))))
        self.assertEqual(len(rows), 58)
        self.assertEqual({r["system"] for r in rows}, {"MAC-Bench"})
        self.assertEqual({r["status"] for r in rows}, {"reserve_only"})

    def audit(self, system="MasDrift", *, checks=None, tested=16, n=75, budget=14848):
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
            self.assertEqual(report["episodes_required"], 14848)
        self.assertEqual(self.audit(n=3, budget=696)["episodes_required"], 696)

    def test_fails_closed_missing_isolation_heldout_count_or_budget(self):
        report = self.audit(checks=["licensed"])
        self.assertIn("pure_input", report["blockers"])
        self.assertIn("no_judge", report["blockers"])
        self.assertIn("models_locked", report["blockers"])
        for bad in (dict(tested=15), dict(tested=17), dict(n=0), dict(budget=14847)):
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
