"""Transport tests only, with an invented report and a local bare remote."""

from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from vs.dispatch import Queue
from vs.report import render
from vs import publish

BATCH = "a0123456789b"


class PublishTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.remote = self.base / "private.git"
        self.local = self.base / "spool"
        self.root = self.base / "work"
        self.out = self.root / "outbox"
        (self.out / "reports").mkdir(parents=True)
        (self.root / "raw.txt").write_text("do not publish")
        self.report = self.out / "reports/finance.R.11.7.md"
        self.rows = {
            "finance.R.11.7": {
                "status": "done",
                "eval.C": 1.0,
                "seconds": None,
                "passed": 1,
            }
        }
        self.write()
        self.git("init", "--bare", "--template=", str(self.remote))

    def git(self, *args):
        env = dict(
            PATH=os.environ["PATH"],
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_CONFIG_NOSYSTEM="1",
            GIT_ALLOW_PROTOCOL="file",
        )
        return subprocess.check_output(
            ["git", "-c", "init.defaultBranch=main", *args],
            cwd=self.base,
            env=env,
            text=True,
        ).strip()

    def bare(self, *args):
        return self.git("--git-dir=" + str(self.remote), *args)

    def write(self):
        summary = dict(
            version=1,
            batch=BATCH,
            demo=True,
            counts=Counter(r["status"] for r in self.rows.values()),
            rows=self.rows,
        )
        (self.out / "summary.json").write_text(json.dumps(summary))
        for name, data in render(summary).items():
            (self.out / name).write_text(data)

    def sync(self, *args, success=True):
        code = publish.main(
            [
                "--root",
                str(self.root),
                "--remote",
                str(self.remote),
                "--checkout",
                str(self.local),
                "--once",
                *args,
            ]
        )
        self.assertEqual(code, 0 if success else 1)

    def test_isolated_exact_branch_idempotent(self):
        with patch.dict(
            os.environ, GIT_DIR=str(self.base / "wrong"), GIT_AUTHOR_NAME="secret"
        ):
            self.sync()
        self.sync()
        self.assertEqual(self.bare("rev-list", "--count", "results"), "1")
        self.assertNotIn("secret", self.bare("log", "--format=%an", "results"))
        self.assertEqual(
            self.bare("ls-tree", "-r", "--name-only", "results").splitlines(),
            [
                "results/DECISIONS.md",
                "results/INDEX.md",
                "results/reports/finance.R.11.7.md",
                "results/summary.json",
            ],
        )
        self.assertEqual(
            self.bare("branch", "--format=%(refname)"), "refs/heads/results"
        )

    def test_private_destination_only(self):
        with self.assertRaises(ValueError):
            publish._destination("git@github.com:example/results.git")
        for repo in ["YujunZhou/VerifierScientist.git", "YUJUNZHOU/verifierscientist"]:
            with self.assertRaises(ValueError):
                publish._destination("git@github.com:" + repo, True)
        uri = "git@github.com:example/results.git"
        self.assertEqual(publish._destination(uri, True), uri)

    def test_sorted_decisions_preserve_existing_records(self):
        self.sync()
        self.rows["daily_life.R"] = {"status": "done", "eval.C": 0, "passed": 1}
        self.write()
        self.sync()
        self.assertEqual(self.bare("rev-list", "--count", "results"), "2")
        self.rows["finance.R.11.7"]["eval.C"] = 1.0000000001
        self.write()
        self.sync(success=False)

    def test_offline_retains_intermediate_snapshot(self):
        offline = self.remote.rename(self.base / "offline")
        self.sync(success=False)
        self.rows["daily_life.S28.23.28"] = {"status": "running"}
        self.write()
        offline.rename(self.remote)
        self.sync()
        self.assertEqual(self.bare("rev-list", "--count", "results"), "2")

    def test_interrupted_acknowledgement_keeps_fast_forward(self):
        self.sync()
        first = (self.local / "published").read_bytes()
        self.rows["daily_life.R"] = {"status": "pending"}
        self.write()
        self.sync()
        (self.local / "published").write_bytes(first)
        self.rows["daily_life.R"]["status"] = "running"
        self.write()
        self.sync()
        self.assertEqual(self.bare("rev-list", "--count", "results"), "3")

    def test_refuse_remote_divergence_and_local_rewrite(self):
        self.sync()
        self.rows["finance.R.11.7"]["eval.C"] = 2
        self.write()
        self.sync(success=False)
        self.assertEqual(self.bare("rev-list", "--count", "results"), "1")
        self.rows["finance.R.11.7"]["eval.C"] = 1
        self.rows["daily_life.R"] = {"status": "pending"}
        self.write()
        self.control(dict(unrelated=True), branch="results")
        tip = self.bare("rev-parse", "results")
        self.sync(success=False)
        self.assertEqual(self.bare("rev-parse", "results"), tip)

    def test_refuse_links_extra_files_or_untrusted_markdown(self):
        original = self.report.rename(self.root / "private")
        self.report.symlink_to(original)
        self.sync(success=False)
        self.report.unlink()
        os.link(original, self.report)
        self.sync(success=False)
        self.report.unlink()
        original.rename(self.report)
        reports = self.report.parent.rename(self.root / "hidden")
        self.report.parent.symlink_to(reports)
        self.sync(success=False)
        self.report.parent.unlink()
        reports.rename(self.report.parent)
        (self.out / ".git").mkdir()
        self.sync(success=False)
        (self.out / ".git").rmdir()
        self.report.write_text("raw text")
        self.sync(success=False)
        self.assertEqual(self.bare("branch"), "")

    def test_refuse_secret_or_nested_fields(self):
        for row in [
            {"status": "pending", "x": 5},
            {"status": "pending", "x": "raw"},
            {"status": "pending", "token": 12},
            {"status": "pending", "x": [0]},
            {"status": "pending", "x": float("nan")},
        ]:
            self.rows["daily_life"] = row
            self.write()
            self.sync(success=False)
        self.assertEqual(self.bare("branch"), "")

    def test_sealed_row_cannot_leak_metrics(self):
        self.rows["target.finance.R"] = {"status": "done", "sealed": 1, "eval.C": 0}
        self.write()
        self.sync(success=False)
        self.assertEqual(self.bare("branch"), "")

    def test_spool_outside_source_checkout(self):
        code = self.base / "code"
        self.git("init", "--template=", str(code))
        self.local = code / "private"
        self.sync(success=False)
        self.assertFalse(self.local.exists())
        self.assertEqual(self.bare("branch"), "")

    def test_no_implicit_destination_or_reused_directory(self):
        self.local.mkdir()
        (self.local / "private").write_text("ignored")
        self.sync(success=False)
        self.assertEqual(self.bare("branch"), "")
        for value in [
            "",
            "origin",
            "ext::example",
            "https://example.com/a/b",
            "git@host:repo",
        ]:
            with self.assertRaises(ValueError):
                publish._destination(value)

    def control(self, data, branch="control"):
        repo = self.base / "operator"
        if not repo.exists():
            self.git("init", "--template=", str(repo))
        (repo / "control.json").write_text(json.dumps(data))
        self.git("-C", str(repo), "add", "control.json")
        self.git(
            "-C",
            str(repo),
            "-c",
            "user.name=fixture",
            "-c",
            "user.email=example@invalid",
            "commit",
            "-q",
            "-m",
            "test",
        )
        self.git(
            "-C",
            str(repo),
            "push",
            "-q",
            "--force",
            str(self.remote),
            "HEAD:refs/heads/" + branch,
        )

    def test_control_opt_in_only_and_idempotent(self):
        q = Queue(self.root)
        q.add("test", {})
        args = ["--control-batch", BATCH]
        command = dict(
            version=1,
            batch=BATCH,
            expires=int(time.time()) + 3600,
            seq=1,
            action="pause",
        )
        self.control(command)
        self.sync()
        self.assertFalse(q.info()["paused"])
        self.sync(*args)
        self.assertTrue(q.info()["paused"])
        q.resume()
        self.sync(*args)
        self.assertFalse(q.info()["paused"])
        for change in [
            dict(seq=2, batch="0" * 12),
            dict(seq=2, expires=1),
            dict(seq=3, action="shell"),
            dict(seq=4, extra="command"),
        ]:
            self.control({**command, **change})
            self.sync(*args)
            self.assertFalse(q.info()["paused"])
        self.control(
            {**command, "action": "reorder", "seq": 5, "priority": 2, "name": "test"}
        )
        self.sync(*args)
        self.assertEqual(q.info()["jobs"]["test"]["priority"], 2)
        self.control({**command, "action": "cancel", "seq": 6, "name": "test"})
        self.sync(*args)
        self.assertEqual(q.status()["test"], "skipped")
