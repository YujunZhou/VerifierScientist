"""Exercise the combined launcher in a temporary checkout with fake launchers."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class Handoff(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.repo = self.base / "repo"
        self.repo.mkdir()
        shutil.copy(Path(__file__).resolve().parents[1] / "both.sh", self.repo)
        self.a, self.b = self.base / "02", self.base / "03"
        self.calls = self.base / "calls"
        for batch in ("g02", "g03"):
            d = self.repo / batch
            d.mkdir()
            (d / (batch + ".sh")).write_text("""
set -eu
echo "${OUT##*/} $*" >> "$CALLS"
case "$1" in
    prepare) mkdir "$OUT"; touch "$OUT/batch.json";;
    node|slurm)
        [[ "${FAIL:-}" != "${OUT##*/}" ]] || exit 9
        if [[ "${HALT:-}" == "${OUT##*/}" ]]; then touch "$OUT/PAUSE"; fi
        ;;
    collect) touch "$OUT/return.zip";;
esac
""")

    def call(self, *args, rc=0, **extra):
        env = dict(
            os.environ,
            OUT02=str(self.a),
            OUT03=str(self.b),
            NODES="12",
            MODELS=str(self.base / "models"),
            CALLS=str(self.calls),
            FAIL="",
            HALT="",
        )
        env.update(extra)
        p = subprocess.run(
            ["bash", str(self.repo / "both.sh"), *args],
            env=env,
            cwd=self.base,
            text=True,
            capture_output=True,
        )
        self.assertEqual(p.returncode, rc, p.stderr)

    def test_sequence(self):
        self.call("prepare")
        self.call("node", "11")
        self.call("collect")
        self.call("collect")
        self.assertEqual(
            self.calls.read_text().splitlines(),
            ["03 prepare", "02 prepare", "02 node 11", "03 node 11", "02 collect", "03 collect"],
        )
        self.call("slurm", rc=2)

    def test_protect_existing_paths(self):
        self.call("prepare", OUT03=str(self.a / "child"), rc=1)
        self.a.mkdir()
        self.call("prepare", rc=2)
        self.assertFalse(self.calls.exists())

    def test_pause_and_failure(self):
        self.call("prepare")
        self.call("node", "4", FAIL="02", rc=9)
        self.call("slurm", HALT="02")
        self.assertEqual(self.calls.read_text().splitlines()[-2:], ["02 node 4", "02 slurm"])
