import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vs.cli import _visible_devices, load_run, main
from vs.dispatch import Queue


class Entry(unittest.TestCase):
    def test_uuid_mask_rejected_before_ray(self):
        devices = ",".join(f"GPU-12345678-abcd-abcd-abcd-{i:012}" for i in range(8))
        with (
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES=devices),
            self.assertRaisesRegex(ValueError, "numeric"),
        ):
            _visible_devices({"gpus_per_job": 8, "actor_gpus": 4})

    def test_no_reuse(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "new"
            main(["demo", "--root", str(root), "--once"])
            self.assertEqual(load_run(root)["scope"], "demo")
            self.assertEqual(Queue(root).info()["gpu_hours"], 0)
            self.assertIn("模拟自检", (root / "outbox/INDEX.md").read_text())
            self.assertRaises(
                FileExistsError, main, ["demo", "--root", str(root), "--once"]
            )

    def test_invalid_init(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "new"
            self.assertRaises(
                ValueError,
                main,
                [
                    "init",
                    "--root",
                    str(root),
                    "--data",
                    str(td),
                    "--model",
                    str(td),
                    "--max-jobs",
                    "1",
                    "--gpu-hours",
                    "1",
                ],
            )
            self.assertFalse(root.exists())

    def test_run_script_forwards_group_options(self):
        with tempfile.TemporaryDirectory() as td:
            script = Path(__file__).resolve().parents[1] / "run.sh"
            fake = Path(td) / "python3"
            fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@" "cpus=${CPUS_PER_JOB-}"\n')
            fake.chmod(0o700)
            env = dict(
                PATH=td + os.pathsep + os.environ["PATH"],
                RUN=td + "/run",
                MODEL=td,
                SOURCES=td,
                MAX_JOBS="2",
                GPU_HOURS="30",
                CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
            )

            def args(action, **overrides):
                return subprocess.check_output(
                    ["bash", str(script), action],
                    env=dict(env, **overrides),
                    text=True,
                ).splitlines()

            defaults = args("init")
            self.assertEqual(defaults[defaults.index("--max-jobs") + 1], "2")
            self.assertEqual(defaults[defaults.index("--gpus-per-job") + 1], "8")
            self.assertEqual(defaults[defaults.index("--actor-gpus") + 1], "4")
            custom = args("init", GPUS_PER_JOB="4", ACTOR_GPUS="2")
            self.assertEqual(custom[custom.index("--gpus-per-job") + 1], "4")
            self.assertEqual(custom[custom.index("--actor-gpus") + 1], "2")
            self.assertIn("cpus=24", args("start"))
            self.assertIn("cpus=16", args("start", CPUS_PER_JOB="16"))
