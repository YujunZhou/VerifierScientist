import unittest
import tempfile
import io
import json
import os
import subprocess
import sys
import uuid
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch
from vs import cli
from vs.dispatch import Queue, Paused
from vs.runtime import isolated_job


class SingleStage(unittest.TestCase):
    def test_fresh_worker_and_pause(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            q = Queue(root)
            cfg = {"scope": "demo"}
            do = isolated_job(q, cfg)
            q.add("start", dict(kind="preflight"))
            q.run(do)
            self.assertTrue(q.result("start")["passed"])
            q.pause()
            with self.assertRaises(Paused):
                do("probe", dict(kind="probe", domain="finance", n=8), root)

    def test_compare_rejects_missing_seed_or_repeat(self):
        from vs.comparison import validate_panel
        from vs.plan import SEEDS

        rows = {str(s): {"t": [dict(Y=1)] * 24} for s in SEEDS}
        validate_panel(rows, {"t": True}, 24)
        with self.assertRaises(ValueError):
            validate_panel(rows, {"t": True}, 32)
        with self.assertRaises(ValueError):
            validate_panel(rows, {"t": False}, 24)
        rows.pop(str(SEEDS[-1]))
        with self.assertRaises(ValueError):
            validate_panel(rows, {"t": True}, 24)


class GroupLaunch(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for key in ("CPUS_PER_JOB", "GPUS_PER_JOB", "ACTOR_GPUS"):
            os.environ.pop(key, None)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "run"
        self.args = ["--root", str(self.root)]
        model = Path(tmp.name) / "mock"
        model.mkdir()
        self.model = model
        (model / "config.json").write_text('{"model_type":"qwen3_5"}')
        (model / "mock.safetensors").touch()
        for domain in cli.DOMAINS:
            (model / domain).mkdir()
            (model / domain / "manifest.json").touch()
        self.init_args = [
            "init", *self.args, "--data", str(model), "--model", str(model),
            "--gpu-hours", "100", "--max-jobs", "2",
        ]
        fake_pin = patch.object(cli, "data_pin", return_value="synthetic")
        fake_pin.start()
        self.addCleanup(fake_pin.stop)

    def test_model_families_checked_before_init(self):
        with self.assertRaisesRegex(ValueError, "Qwen3-8B"):
            cli.main(self.init_args + ["--alternate", str(self.model)])
        (self.model / "config.json").write_text('{"model_type":"qwen3"}')
        with self.assertRaisesRegex(ValueError, "Qwen3.5-4B"):
            cli.main(self.init_args)
        self.assertFalse(self.root.exists())

    def test_cpu_and_group_overrides_checked_before_launch(self):
        cli.main(self.init_args)
        with (
            patch("vs.cli.subprocess.Popen") as launch,
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"),
        ):
            for key, value in (
                ("CPUS_PER_JOB", "0"),
                ("CPUS_PER_JOB", "13"),
                ("GPUS_PER_JOB", "4"),
                ("ACTOR_GPUS", "2"),
            ):
                with patch.dict(os.environ, {key: value}), self.assertRaises(ValueError):
                    cli.main(["launch", *self.args])
            launch.assert_not_called()

    def test_bf16_probe_verifies_each_device(self):
        class FakeDriver:
            def cuInit(self, flags):
                return 0

            def cuDeviceGetCount(self, p):
                p._obj.value = 3

            def cuDeviceGet(self, p, ordinal):
                p._obj.value = ordinal

            def cuDeviceGetUuid(self, p, gpu):
                p._obj[0] = gpu.value

            def cuDeviceComputeCapability(self, major, minor, gpu):
                major._obj.value = 9 if gpu.value < 2 else 7

        with patch("ctypes.CDLL", return_value=FakeDriver()):
            with self.assertRaisesRegex(RuntimeError, "GPU 2 lacks native BF16"):
                cli._probe_cuda()

    def test_default_groups_and_unused_devices(self):
        cli.main(self.init_args)
        cfg = cli.load_run(self.root)
        self.assertEqual((cfg["gpus_per_job"], cfg["actor_gpus"]), (8, 4))
        devices = [str(x) for x in reversed(range(26))]
        notes = io.StringIO()
        with (
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(devices)),
            patch("vs.cli.subprocess.Popen") as launch,
            redirect_stderr(notes),
        ):
            launch.return_value.wait.return_value = 0
            self.assertEqual(cli.main(["launch", *self.args]), 0)
        self.assertEqual(
            [c.kwargs["env"]["CUDA_VISIBLE_DEVICES"] for c in launch.call_args_list],
            [",".join(devices[:8]), ",".join(devices[8:16])],
        )
        self.assertIn("10", notes.getvalue())
        self.assertIn("unused", notes.getvalue())

    def test_rejects_invalid_group_shapes_before_creating_campaign(self):
        for size, actor in ((1, 1), (2, 1), (4, 4), (8, 5), (3, 0), (-8, 4)):
            with self.subTest(size=size, actor=actor), self.assertRaises(ValueError):
                cli.main(self.init_args + [
                    "--gpus-per-job", str(size), "--actor-gpus", str(actor)
                ])
            self.assertFalse(self.root.exists())

    def test_no_partial_group_or_duplicate_ids(self):
        cli.main(self.init_args + ["--gpus-per-job", "4", "--actor-gpus", "2"])
        with patch("vs.cli.subprocess.Popen") as launch:
            for devices in ("", "0", "0,1,2", "0,1,2,0", "0,01,1,2", "0,1,x,3"):
                with (
                    self.subTest(devices=devices),
                    patch.dict(os.environ, CUDA_VISIBLE_DEVICES=devices),
                    self.assertRaises(ValueError),
                ):
                    cli.main(["launch", *self.args])
            for devices in ("0", "0,1,2,3,4"):
                with (
                    patch.dict(os.environ, CUDA_VISIBLE_DEVICES=devices),
                    self.assertRaises(ValueError),
                ):
                    cli.main(["worker", *self.args, "--once"])
            launch.assert_not_called()

    def test_worker_uses_one_whole_group_and_checks_hardware(self):
        cli.main(self.init_args + ["--gpus-per-job", "3", "--actor-gpus", "2"])
        ids = [uuid.uuid4().hex for _ in range(3)]
        with (
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES="6,3,4"),
            patch("vs.cli._device_uuids", return_value=ids) as probe,
            patch("vs.cli.isolated_job") as handler,
            patch("vs.cli.expand"),
            patch("vs.cli.publish"),
        ):
            self.assertEqual(cli.main(["worker", *self.args, "--once"]), 0)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "6,3,4")
            cfg = handler.call_args.args[1]
            self.assertEqual((cfg["gpus_per_job"], cfg["actor_gpus"]), (3, 2))
            for bad in (ids[:2], [ids[0], ids[0], ids[1]]):
                probe.return_value = bad
                with self.assertRaises(RuntimeError):
                    cli.main(["worker", *self.args, "--once"])
            handler.assert_called_once()

    def test_worker_rejects_legacy_or_changed_group(self):
        cli.main(self.init_args)
        path = self.root / "campaign.json"
        cfg = json.loads(path.read_text())
        cfg["actor_gpus"] = 2
        path.write_text(json.dumps(cfg))
        with self.assertRaises(ValueError):
            cli.load_run(self.root)
        del cfg["gpus_per_job"]
        path.write_text(json.dumps(cfg))
        with self.assertRaises(ValueError):
            cli.load_run(self.root)

    def test_same_node_overlap_excluded_across_processes(self):
        a, b, c = [uuid.uuid4().hex for _ in range(3)]
        other = self.root.with_name("other")
        for root in (self.root, other):
            Queue(root)

        def acquire(root, ids):
            return subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from pathlib import Path\nfrom vs.cli import _exclusive_gpus\n"
                    f"with _exclusive_gpus(Path({str(root)!r}), {ids!r}): pass",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )

        with cli._exclusive_gpus(self.root, [a, b]):
            for root in (self.root, other):
                overlap = acquire(root, [c, b])
                self.assertNotEqual(overlap.returncode, 0)
                self.assertIn("already in use", overlap.stderr)
                self.assertEqual(acquire(root, [c]).returncode, 0)
        self.assertEqual(acquire(self.root, [a, b]).returncode, 0)
