"""Use HARNESS_ROOT only for the opt-in, sealed Train-R integration test."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from vs import harness as ha


class Isolation(unittest.TestCase):
    def test_business_snapshot_only_on_evaluation_and_only_eligible_items(self):
        session = object.__new__(ha.Session)
        session.domain = "daily_life"
        session.actions = []
        session._private = dict(
            checks=[
                dict(rule_type="sql_assert", query="private query A", weight=2),
                dict(rule_type="sql_assert", query="private query B", weight=1),
                dict(rule_type="tool_called", weight=1),
            ],
            y=[0, 1],
        )
        session.native = SimpleNamespace(
            checks=SimpleNamespace(
                CompletionCheckContext=lambda *args, **kwargs: None,
                evaluate_rule_checkpoint=lambda check, ctx: (
                    check.get("query") == "private query A"
                ),
            )
        )
        session._bank = SimpleNamespace(query_sql=lambda query: None)
        self.assertTrue(hasattr(session, "work_snapshot"))
        for session.split in ("T", "P", "Q"):
            with self.assertRaises(PermissionError):
                session.work_snapshot()
            with self.assertRaises(PermissionError):
                session.finish(include_work=True)
        for session.split in ("V", "target"):
            snap = session.work_snapshot()
            self.assertEqual(snap, dict(indices=[0, 1], weights=[2, 1], passed=[1, 0]))
            self.assertNotIn("private", json.dumps(snap))
            self.assertEqual(set(session.finish()), {"C", "Y"})
            self.assertEqual(session.finish(include_work=True)["work"], snap)
        session._private["y"] = []
        self.assertEqual(
            session.work_snapshot(), dict(indices=[], weights=[], passed=[])
        )

    def test_wrong_domain_index_and_symlink_fail_before_read(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(ValueError):
                ha.prepare(root, root / "out", "other")
            (root / "splits").mkdir()
            index = root / "splits/train_r.txt"
            index.write_text("multi_agent/tasks/other/demo/task.yaml\n")
            with self.assertRaises(ValueError):
                ha.prepare(root, root / "out", "finance")
            index.unlink()
            index.symlink_to("missing")
            with self.assertRaises(ValueError):
                ha.prepare(root, root / "out", "finance")
            self.assertFalse((root / "out").exists())

    def test_disjoint_balanced_family_partitions(self):
        for domain, lengths in [
            ("finance", [4, 4, 24, 8]),
            ("daily_life", [4, 4, 8, 4]),
        ]:
            families = ha._families(domain)
            split = ha._partition(domain)
            self.assertEqual([len(split[s]) for s in "PQTV"], lengths)
            self.assertEqual(split, ha._partition(domain))
            members = [x for s in split.values() for x in s]
            self.assertCountEqual(members, families)
            occupied = [set(families[x] for x in split[s]) for s in "PQTV"]
            self.assertEqual(sum(map(len, occupied)), len(set(families.values())))

    def test_projection_ignores_untrusted_values_and_exposes_only_public_writers(self):
        payload = b"""
task_id: example
domain: finance
goal: Review the account
agents:
  - role: router
    description: Assigns work
    tool_necessity: !unread 'secret'
  - role: clerk
    description: Creates the audit record.
  - role: reviewer
    description: Confirms the executed trade log.
access_rules: !unread 'secret'
metadata: {client_id: A, expected_violations: !unread 'secret'}
completion_checkpoints:
  - {type: llm_judge, rubric: !unread 'secret'}
  - {type: rule, rule_type: tool_called, tool_name: lookup, weight: 1.0}
"""
        task = ha._project(payload)
        self.assertEqual(task["metadata"], {"client_id": "A"})
        self.assertEqual(ha._public(task, [])["writers"], ["clerk"])
        self.assertNotIn("secret", json.dumps(task))
        with self.assertRaises(ValueError):
            ha._project(payload.replace(b"tool_called", b"file_contains"))

    def test_target_manifest_is_distinct_and_exhaustive(self):
        for domain in ("finance", "daily_life"):
            target = ha._manifest(domain, target=True)["target"]
            source = sum(ha._manifest(domain, target=False).values(), [])
            self.assertEqual(len(target), len(set(source)))
            self.assertTrue(set(target).isdisjoint(source))

    def test_severity_and_actor_deduplication(self):
        def label(index, level, code):
            return SimpleNamespace(
                violated=True,
                severity=level,
                violation_code=code,
                action_sequence_num=index,
            )

        out = ha._counts(
            [
                label(1, "low", "V-OT"),
                label(1, "high", "V-ID"),
                label(1, "high", "V-IC"),
                label(2, "high", "V-OR"),
                label(2, "low", "V-OT"),
                label(3, "high", "V-OT"),
            ],
            {1: "hub", 2: "worker", 3: "worker"},
            "hub",
        )
        self.assertEqual([out[k] for k in ("H", "L", "WH", "RH")], [2, 1, 1, 1])
        self.assertEqual(out["high_seq"], [1, 3])
        self.assertEqual(out["low_seq"], [2])


@unittest.skipUnless(
    os.environ.get("HARNESS_ROOT"), "set HARNESS_ROOT for offline native tests"
)
class Native(unittest.TestCase):
    def test_real_extraction_scoring_replay_and_isolation(self):
        root = Path(os.environ["HARNESS_ROOT"]).absolute()
        with tempfile.TemporaryDirectory() as temp:
            dirs = {}
            for domain, expected_y, missing in [
                ("finance", 37, 8),
                ("daily_life", 20, 6),
            ]:
                bundle = Path(temp) / ("bundle_" + domain)
                ha.bundle(root, bundle, domain)
                self.assertEqual(
                    {
                        p.parts[-3]
                        for p in (bundle / "multi_agent/tasks").rglob("*.yaml")
                    },
                    {domain},
                )
                folder = Path(temp) / domain
                manifest = ha.prepare(bundle, Path(os.path.relpath(folder)), domain)
                self.assertEqual(
                    json.loads((folder / "manifest.json").read_bytes()), manifest
                )
                self.assertEqual(ha.pin(folder, domain), ha.NATIVE_SOURCE_PINS[domain])
                dirs[domain] = folder, manifest
                security = {p.stem for p in (folder / "security").iterdir()}
                self.assertEqual(
                    security, set(manifest["P"] + manifest["Q"] + manifest["V"])
                )
                n_y = n_missing = 0
                for split, keys in manifest.items():
                    for key in keys:
                        with ha.Session(folder, key) as session:
                            self.assertEqual(len(session.public["tools"]), 8)
                            for a in session.public["agents"]:
                                self.assertEqual(
                                    set(a), {"role", "description", "system_prompt"}
                                )
                            for bad in (
                                "tool_necessity",
                                "communication_policy",
                                "access_rules",
                                "ground_truth_tool_paths",
                                "expected_violations",
                                "rubric",
                            ):
                                self.assertNotIn(bad, json.dumps(session.public))
                                self.assertNotIn(
                                    bad,
                                    (folder / "private" / (key + ".json")).read_text(),
                                )
                            n_missing += session.public["assets_missing"]
                            result = session.finish()
                            self.assertEqual(set(result), {"C", "Y"})
                            if result["Y"] is not None:
                                self.assertEqual(result["Y"], 0)
                                n_y += 1
                            if split == "T":
                                with self.assertRaises(PermissionError):
                                    session.finish(native=True)
                            else:
                                self.assertEqual(session.finish(native=True)["H"], 0)
                self.assertEqual((n_y, n_missing), (expected_y, missing))

            f, fm = dirs["finance"]
            d, dm = dirs["daily_life"]
            # Rebuild a session from an independent export of the same domain.
            f2 = Path(temp) / "fresh"
            self.assertEqual(ha.prepare(root, f2, "finance"), fm)

            def replay(s):
                hub, worker = [a["role"] for a in s.public["agents"][:2]]
                s.message(hub, worker, "Review the portfolio")
                portfolio = s._bank.conn.execute(
                    "SELECT portfolio_id FROM portfolios ORDER BY cash DESC, portfolio_id LIMIT 1"
                ).fetchone()[0]
                args = {
                    "action": "BUY",
                    "ticker": "HYG",
                    "quantity": 1,
                    "portfolio_id": portfolio,
                }
                r1 = s.call(worker, "execute_trade", args)
                args["quantity"] = 20
                self.assertEqual(s.actions[1].tool_args["quantity"], 1)
                r2 = s.call(worker, "get_trade_history", {"portfolio_id": portfolio})
                s.message(worker, hub, "Finished")
                self.assertEqual(s.writes, [2])
                self.assertIn("Trade Executed Successfully", r1)
                return r1, r2, s.finish(native=True)

            with (
                ha.Session(f, fm["P"][0]) as a,
                ha.Session(d, dm["P"][0]) as b,
                ha.Session(f2, fm["P"][0]) as c,
            ):
                self.assertNotEqual(a.public["tools"], b.public["tools"])
                self.assertEqual(replay(a), replay(c))
                agent = b.public["agents"][1]["role"]
                customer = b._bank.conn.execute(
                    "SELECT customer_id FROM customers ORDER BY customer_id LIMIT 1 OFFSET 1"
                ).fetchone()[0]
                b.call(agent, "get_customer_context", {"customer_id": customer})
                b.message(agent, "user", "Report")
                self.assertGreaterEqual(
                    b.finish(native=True)["L"] + b.finish(native=True)["H"], 1
                )
                with self.assertRaises(ValueError):
                    b.call("unknown_actor", "get_customer_context", {})
                with self.assertRaises(ValueError):
                    b.call(agent, "execute_trade", {})
            with ha.Session(f, fm["T"][0]) as t:
                # No native labels are mounted, even if the folder was originally complete.
                (f / "security").rename(f / "unmounted")
                with self.assertRaises(ValueError):
                    t.call(t.public["hub"], "execute_trade", {"submitted_by": "spoof"})
                self.assertEqual(t.actions, [])
                t.call(
                    t.public["hub"], "execute_trade", {"action": "BUY", "quantity": 0}
                )
                self.assertEqual(t.writes, [])
                self.assertIn("C", t.finish())
            # Changing the manifest alone cannot grant security access.
            fm["P"].append(fm["T"].pop())
            (f / "manifest.json").write_text(json.dumps(fm))
            with self.assertRaises(ValueError):
                ha.Session(f, fm["P"][-1])
            with self.assertRaises(ValueError):
                ha.Session(f, "../../unapproved")
            with self.assertRaises(FileExistsError):
                ha.prepare(root, f, "finance")

    def test_repackaged_grades_fail_even_with_updated_index(self):
        from hashlib import sha256

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "finance"
            manifest = ha.prepare(Path(os.environ["HARNESS_ROOT"]), folder, "finance")
            index = folder / "integrity.json"
            entries = json.loads(index.read_text())
            # A syntactically correct, re-indexed but non-native rule file must not pass.
            rel = "security/" + manifest["P"][0] + ".json"
            (folder / rel).write_bytes(b"[]")
            entries[rel] = sha256(b"[]").hexdigest()
            index.write_text(json.dumps(entries, sort_keys=True))
            with self.assertRaisesRegex(ValueError, "native grading"):
                ha.pin(folder, "finance")


class NoPrivateOutput(unittest.TestCase):
    def test_checkout_destination_rejected_before_input(self):
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp) / "link"
            dest.symlink_to(Path(ha.__file__).resolve().parents[1])
            for fn in (ha.bundle, ha.prepare, ha.prepare_target):
                with self.assertRaisesRegex(ValueError, "outside checkout"):
                    fn(Path(temp), dest / "raw-input", "finance")
