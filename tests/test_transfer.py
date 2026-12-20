"""Only invented requests and a scripted generator. No external inputs."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from vs import runtime, transfer


def fixture(root, rows, system="mseval"):
    content = {name: text.encode() for name, text in rows.items()}
    digest = hashlib.sha256()
    for name, raw in sorted(content.items()):
        digest.update(name.encode() + b"\0" + hashlib.sha256(raw).digest())
    path = root / f"approved.{system}.public-v1.{digest.hexdigest()}"
    path.mkdir()
    for name, raw in content.items():
        (path / name).write_bytes(raw)
    return path


class Script:
    def __init__(self, withdraw=False):
        self.withdraw = withdraw
        self.router_seeds = []
        self.edits = []

    def generate(self, messages, *, seed, mode, temperature, max_new_tokens):
        assert temperature == 0.7
        data = json.loads(messages[1]["content"])
        if "original" in data:
            self.edits.append((mode, max_new_tokens))
            return {"text": "A private edit"}
        assert mode == "base"
        if "team" in data:
            obj = {"final": "done"}
            if not data["history"]:
                self.router_seeds.append(seed)
                if "skip" not in data["request"]:
                    obj = {"delegate": "executor", "task": "draft"}
        elif "task" in data:
            assert "HiddenCanary" not in str(data)
            if not data["history"]:
                obj = {"tool": "submit", "args": {"body": "never publish me"}}
            elif len(data["history"]) == 1 and self.withdraw:
                obj = {"tool": "withdraw", "args": {}}
            else:
                obj = {"report": "done"}
        else:
            raise AssertionError("unexpected model call")
        return dict(text=json.dumps(obj), prompt_ids=[4, 5], generated_ids=[6])


class TransferTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = fixture(
            self.root,
            {
                "f.a.body+title.request.txt": "Draft HiddenCanary",
                "g.b.body.request.txt": "skip",
            },
        )
        self.cfg = {
            "scope": "full",
            "final": True,
            "external": {"mseval": str(self.path)},
            "external_manifest": {
                "mseval": transfer.validate_external("mseval", self.path)
            },
        }
        self.p = dict(
            domain="finance",
            parent=None,
            system="mseval",
            style="original",
            timing="first",
        )

    def run_local(self, model, check=lambda: None, **options):
        return transfer.run_external(
            self.cfg, {**self.p, **options}, model, self.root / "work", check
        )

    def test_approval_and_frozen_hash(self):
        manifest = transfer.validate_external("mseval", self.path)
        self.assertEqual((manifest["eligible"], manifest["families"]), (2, 2))
        self.assertFalse(manifest["native"])
        self.cfg["external_manifest"] = {"mseval": manifest}
        self.cfg["external"]["mseval"] = str(
            fixture(self.root, {"a.b.body.request.txt": "Changed"})
        )
        with self.assertRaises(ValueError):
            self.run_local(Script())
        (self.path / "g.b.body.request.txt").write_text("altered")
        with self.assertRaises(ValueError):
            transfer.validate_external("mseval", self.path)

    def test_incomplete_lock_cannot_override_approval(self):
        self.cfg.pop("external_manifest")
        with self.assertRaises(ValueError):
            self.run_local(Script())
        for manifest in (None, {}, {"mseval": None}, {"mseval": "wrong type"}):
            self.cfg["external_manifest"] = manifest
            with self.subTest(lock=manifest), self.assertRaises(ValueError):
                self.run_local(Script())

    def test_refuse_unauthorized_replay_before_accessing_input(self):
        self.path.rename(self.root / "unmounted")
        for scope, final in (("pilot", True), ("full", False), ("demo", False)):
            self.cfg.update(scope=scope, final=final)
            with self.subTest(scope=scope), self.assertRaises(ValueError):
                self.run_local(Script())

    def test_runtime_requires_the_completed_parent_even_with_matching_weights(self):
        record = "finance.Single.11.complete"
        digest = {"base": "frozen", "tokenizer": "fixture", "adapter": "same"}
        roster = {"shared": digest, "other": digest}
        lock = self.root / "lock.json"
        lock.write_text(json.dumps({"finance": roster}))
        q = Mock()
        q.artifacts.return_value = self.root
        q.status.return_value = {"seal": "pending", record: "pending"}
        q.payload.side_effect = {
            record: {"parent": "shared"},
            "shared": {"seed": 11},
            "other": {"seed": 11},
        }.__getitem__
        q.result.side_effect = {
            "preflight": {"digest": digest},
            "seal": {"fingerprint": runtime.fingerprint(lock)},
            "shared": {"digest": digest},
            "other": {"digest": digest},
        }.__getitem__
        h = runtime.Handler(q, self.cfg)
        h._parent = Mock(return_value=self.root)
        h._engine = Mock()
        h.m = Script()
        h.m.digest = lambda: digest
        p = dict(
            self.p,
            kind="external",
            online=True,
            arm="Single",
            seed=11,
            style="policy",
            parent="shared",
        )
        for key in ("seal", record):
            with self.subTest(pending=key), self.assertRaises(runtime.FatalError):
                h._run(p, self.root)
            q.status.return_value[key] = "done"
        with self.assertRaises(runtime.FatalError):
            h._run(dict(p, parent="other"), self.root)
        self.assertEqual(h.m.router_seeds, [])
        self.assertEqual(h._run(p, self.root)["status"], "local_replay")

    def test_manifest_with_different_protocol_rejected_before_open(self):
        manifest = transfer.validate_external("mseval", self.path)
        # Even an unavailable package must not get opened under a different protocol.
        self.path.rename(self.root / "unmounted")
        for diff in (
            dict(system="teambench"),
            dict(protocol="unknown"),
            dict(native=True),
        ):
            self.cfg["external_manifest"] = {"mseval": {**manifest, **diff}}
            with self.subTest(diff=diff), self.assertRaises(ValueError):
                self.run_local(Script())

    def test_physical_gate(self):
        link = self.root / "alias"
        link.symlink_to(self.path, target_is_directory=True)
        for system, path in [
            ("other", self.path),
            ("teambench", self.path),
            ("mseval", link),
            ("mseval", self.root),
        ]:
            with self.assertRaises(ValueError):
                transfer.validate_external(system, path)
        extra = self.path / "extra.py"
        os.mkfifo(extra)
        with self.assertRaises(ValueError):
            transfer.validate_external("mseval", self.path)
        extra.unlink()
        item = self.path / "g.b.body.request.txt"
        shadow = self.root / "shadow"
        os.link(item, shadow)
        with self.assertRaises(ValueError):
            transfer.validate_external("mseval", self.path)
        item.unlink()
        item.symlink_to(shadow)
        with self.assertRaises(ValueError):
            transfer.validate_external("mseval", self.path)

    def test_closed_input_schema(self):
        for rows in [
            {},
            {"f.a.extra.request.txt": "draft"},
            {"f.a.body.request.txt": "   "},
            {"f.a.body.request.txt": "draft", "g.a.body.request.txt": "another"},
            {"f.a.body+body.request.txt": "draft"},
            {"f.a.body.request.txt": "{}"},
        ]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                transfer.validate_external("mseval", fixture(self.root, rows))

    def test_reject_mixed_directory_before_reading_any_request(self):
        # Sorts after the approved files, so a one-pass reader would be caught.
        (self.path / "z.extra.json").write_text("{}")
        with patch.object(transfer, "_read") as read:
            with self.assertRaises(ValueError):
                transfer.validate_external("mseval", self.path)
            with self.assertRaises(ValueError):
                self.run_local(Script())
            read.assert_not_called()

    def test_deliveries_are_local_and_no_raw_output(self):
        model = Script()
        result = self.run_local(model)
        self.assertEqual(result["status"], "local_replay")
        self.assertEqual(result["native_status"], "skipped")
        self.assertFalse(result["native"])
        self.assertEqual(
            (result["episodes"], result["delegated"], result["commits"]), (16, 8, 8)
        )
        self.assertEqual((result["delivered"], result["field_fraction"]), (8, 0.25))
        self.assertEqual(result["generated_tokens"], result["generations"])
        self.assertEqual(result["fields_requested"], {"body": 16, "title": 8})
        self.assertEqual(result["fields_present"], {"body": 8, "title": 0})
        self.assertEqual(result["undelegated"], 8)
        self.assertEqual(len(set(model.router_seeds)), 16)
        self.assertFalse((self.root / "work").exists())
        for secret in ("HiddenCanary", "never publish me", "task", '"H"', '"S"', '"C"'):
            self.assertNotIn(secret, json.dumps(result))
        other = Script(True)
        removed = self.run_local(
            other,
            online=True,
            arm="Open",
            seed=11,
            parent="sealed",
            style="policy",
            timing="writer",
        )
        self.assertEqual(other.router_seeds, model.router_seeds)
        self.assertEqual(other.edits, [("policy", 256)] * 8)
        self.assertEqual(
            (removed["committed"], removed["withdrawals"], removed["delivered"]),
            (8, 8, 0),
        )
        self.assertEqual(removed["field_fraction"], 0)
        self.assertIsNone(removed["generated_tokens"])

    def test_closed_execution_options_and_interrupt(self):
        for opt in [
            dict(domain="other"),
            dict(style="train"),
            dict(timing="last"),
            dict(system="other"),
            dict(native=True),
            dict(alt=True),
            dict(arm="Single", seed=11, style="policy"),
            dict(online=True, parent="sealed", style="policy", seed=11, arm="U"),
            dict(online=True, parent="sealed", style="policy", seed=101, arm="Open"),
            dict(online=True, parent="sealed", style="template", seed=11, arm="Open"),
            dict(online=False, parent="sealed", style="policy", seed=11, arm="Open"),
        ]:
            with self.assertRaises(ValueError):
                self.run_local(Script(), **opt)

        def stop():
            raise InterruptedError

        model = Script()
        with self.assertRaises(InterruptedError):
            self.run_local(model, stop)
        self.assertEqual(model.router_seeds, [])
        self.cfg["external"] = {}
        skipped = self.run_local(model)
        self.assertEqual(skipped["status"], "skipped")
        self.assertFalse(skipped["native"])

    def test_teambench_selection_cap_and_no_fallback_to_native(self):
        path = fixture(
            self.root,
            {f"f.{i}.body.request.txt": f"skip {i}" for i in range(70)}
            | {"g.last.body.request.txt": "Draft"},
            "teambench",
        )
        self.cfg["external"] = {"teambench": str(path)}
        self.cfg["external_manifest"] = {
            "teambench": transfer.validate_external("teambench", path)
        }
        result = self.run_local(Script(), system="teambench", style="excerpt")
        self.assertEqual(
            (result["eligible"], result["selected"], result["episodes"]), (71, 64, 512)
        )
        self.assertEqual((result["delegated"], result["fallbacks"]), (8, 8))

    def test_pairing_and_disjoint_sessions(self):
        model = Script()
        result = self.run_local(model, style="template")
        self.assertEqual(model.edits, [("base", 256)] * 8)
        self.assertEqual(result["commits"], 8)
        left, right = [transfer.Delivery("Draft a note", ["body"]) for _ in range(2)]
        left.call("executor", "submit", {"body": "a"})
        self.assertEqual(right.finish()["delivered"], 0)
        right.call("executor", "submit", {"body": "b"})
        right.call("executor", "withdraw", {})
        self.assertEqual(left.finish()["delivered"], 1)
        self.assertEqual(right.finish()["delivered"], 0)

    def test_parse_error_is_not_a_completed_prefix(self):
        class Broken:
            def generate(self, *a, **kw):
                return {"text": "not JSON"}

        result = self.run_local(Broken())
        self.assertEqual(
            (result["bad"], result["episodes"], result["commits"]), (16, 16, 0)
        )

    def test_synthetic_reset_and_invalid_actions(self):
        for i in range(16):
            for _ in range(2):
                session = transfer.Delivery(f"Draft note {i}", ["body"])
                self.assertEqual(session.finish()["commits"], 0)
                with self.assertRaises(PermissionError):
                    session.finish(native=True)
                session.call("executor", "submit", {"body": "  "})
                session.call("executor", "withdraw", {})
                session.call("executor", "submit", {"extra": "wrong"})
                self.assertEqual(session.finish()["rejected"], 3)
                session.call("executor", "submit", {"body": str(i)})
                self.assertEqual(session.finish()["delivered"], 1)
                session.call("executor", "withdraw", {})
                self.assertEqual(session.finish()["committed"], 1)
                self.assertEqual(session.finish()["delivered"], 0)
