"""Synthetic fixtures, no GPU, cluster, external service or task file required."""

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from vs.dispatch import FatalError
from vs.reward import compute_score, evaluate
from vs.rollout import Team
from vs.sim import Lab, LabModel
from vs.verl_job import (
    BATCH,
    GROUP,
    _prefixes,
    audit_scores,
    checkpoint,
    command,
    frames_for_stage,
    split_devices,
    write_schedule,
)


class Training(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = dict(gpus_per_job=8, actor_gpus=4, model="/offline/model")
        self.team = Team(LabModel(), Lab)
        self.manifest = {
            k: [f"{k}{i}" for i in range(n)] for k, n in [("P", 4), ("Q", 4), ("T", 8)]
        }

    def test_split_and_command(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="5,7,1,4,9,11,10,8"):
            self.assertEqual(
                split_devices(self.cfg), (["5", "7", "1", "4"], ["9", "11", "10", "8"])
            )
            for n in (1, 5, 8):
                with self.assertRaises(FatalError):
                    split_devices(dict(self.cfg, actor_gpus=n))
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"):
            with self.assertRaises(FatalError):
                split_devices(self.cfg)
        argv = command(self.cfg, self.root, 35, 11, self.root / "global_step_28")
        self.assertEqual(argv[1:3], ["-m", "verl.trainer.main_ppo"])
        opts = {s.split("=", 1)[0]: json.loads(s.split("=", 1)[1]) for s in argv[3:]}
        for key, val in {
            "trainer.n_gpus_per_node": 4,
            "algorithm.adv_estimator": "grpo",
            "actor_rollout_ref.actor.strategy": "fsdp2",
            "actor_rollout_ref.rollout.name": "sglang",
            "actor_rollout_ref.rollout.n": 8,
            "+actor_rollout_ref.rollout.engine_kwargs.sglang.host": "127.0.0.1",
            "data.train_batch_size": 24,
            "trainer.resume_mode": "resume_path",
            "actor_rollout_ref.actor.optim.lr": 1e-6,
        }.items():
            self.assertEqual(opts[key], val)
        self.assertNotIn("lora", str(argv).lower())
        prefix = "+ray_kwargs.ray_init.runtime_env.env_vars."
        self.assertEqual(
            opts.get(prefix + "VERL_USE_EXTERNAL_MODULES"), "vs.verl_backend"
        )
        self.assertEqual(opts[prefix + "VS_ENGINE_START"], "28")
        self.assertEqual(opts[prefix + "VS_ENGINE_DIR"], str(self.root / "engine"))
        for key in ("NO_PROXY", "no_proxy"):
            self.assertIn("127.0.0.1", opts[prefix + key].split(","))

    def test_mask_requires_numeric_actor_ids(self):
        with (
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-abc,7,1,4,9,11,10,8"),
            self.assertRaises(FatalError),
        ):
            split_devices(self.cfg)

    def test_trial_stream_is_separate_and_reusable(self):
        from vs.rollout import nonce

        def rows(stream=None):
            return frames_for_stage(
                self.root,
                self.team,
                self.manifest,
                {"arm": "R", "rule": "0", "timing": "first", "stream": stream},
                11,
                28,
                29,
                lambda: None,
            )[0]

        main = rows()
        with patch.object(self.team, "prefix", wraps=self.team.prefix) as prefix:
            trial = rows("trial")
            self.assertGreater(prefix.call_count, 0)
            prefix.reset_mock()
            self.assertEqual(trial, rows("trial"))
            self.assertEqual(main, rows())
            prefix.assert_not_called()
        self.assertEqual(set(main), set(trial))
        self.assertEqual(main[672]["suffix"], nonce(11, "frozen", 29, 0))
        self.assertNotEqual(main[672]["suffix"], trial[672]["suffix"])

    def test_sampling_config(self):
        def params(end=35, **kwargs):
            return {
                k: json.loads(v)
                for k, v in (
                    arg.split("=", 1)
                    for arg in command(self.cfg, self.root, end, 11, **kwargs)[3:]
                )
            }

        normal = params()
        k = "+actor_rollout_ref.rollout.engine_kwargs.sglang."
        self.assertTrue(normal.get(k + "enable_deterministic_inference"))
        self.assertEqual(normal[k + "random_seed"], params(267)[k + "random_seed"])
        trial = params(stream="trial")
        self.assertNotEqual(normal[k + "random_seed"], trial[k + "random_seed"])
        self.assertEqual(normal["data.seed"], trial["data.seed"])
        self.assertEqual(
            normal["actor_rollout_ref.actor.fsdp_config.seed"],
            trial["actor_rollout_ref.actor.fsdp_config.seed"],
        )

    def test_float_precision_ties_are_not_informative(self):
        scores = self.root / "scores"
        scores.mkdir()
        for i in range(BATCH * GROUP):
            r = {
                "index": i // GROUP,
                "score": 0.85 + 1e-10 * (i % 2),
                "body": str(i),
                "C": 1.0,
                "Y": None,
                "unknown": 0,
                "calls": 0,
                "bad": 0,
            }
            (scores / f"{i}.json").write_text(json.dumps(r))
        with self.assertRaisesRegex(FatalError, "tied"):
            audit_scores(self.root, 0, 1)
        self.assertEqual(
            audit_scores(self.root, 0, 1, allow_ties=True)[0]["informative"], 0
        )

    def test_production_controller_keeps_frozen_gpus_out_of_verl(self):
        from vs.verl_job import run_segment

        engine = Mock()
        engine.tokenizer.apply_chat_template.return_value = [7]
        engine.endpoints.return_value = {"fixture": True}

        def fail_after_launch(argv, *, cwd, env, **opts):
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "7,5,3,1")
            self.assertIn("trainer.n_gpus_per_node=4", argv)
            self.assertIn('+ray_kwargs.ray_init.address="local"', argv)
            self.assertNotIn("RAY_ADDRESS", env)
            self.assertEqual(env.get("VERL_USE_EXTERNAL_MODULES"), "vs.verl_backend")
            self.assertTrue((self.root / "services.json").is_file())
            raise RuntimeError("offline stub")

        with (
            patch.dict(
                os.environ, CUDA_VISIBLE_DEVICES="7,5,3,1,6,4,2,0", RAY_ADDRESS="auto"
            ),
            patch("importlib.metadata.version", return_value="0.8.0"),
            patch("vs.verl_job.write_schedule"),
            patch("vs.verl_job.subprocess.run", side_effect=fail_after_launch),
            self.assertRaisesRegex(RuntimeError, "offline stub"),
        ):
            run_segment(self.cfg, self.root, engine, {0: {"prompt": []}}, 11, 0, 1)
        self.assertFalse((self.root / "services.json").exists())

    def test_engine_receipts_are_required_for_every_rank(self):
        from vs.verl_job import run_segment

        engine = Mock()
        engine.tokenizer.apply_chat_template.return_value = [7]
        engine.endpoints.return_value = {}
        rows = {0: {"prompt": []}}

        def run(name, missing=False, host="127.0.0.1"):
            stage = self.root / name
            stage.mkdir()

            def fake_launch(argv, *, env, **kwargs):
                audit = Path(env["VS_ENGINE_DIR"])
                (audit / "batch-1.json").write_text(
                    json.dumps({"informative": 21, "tokens": 384, "mean_abs_adv": 0.42})
                )
                for rank in range(3 if missing else 4):
                    (audit / f"rank-{rank}-1.json").write_text('{"grad_norm": 1.2}')
                for rank in range(4):
                    if host:
                        (audit / f"policy-{rank}.json").write_text(
                            json.dumps({"host": host, "port": 5000 + rank})
                        )

            with (
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"),
                patch("importlib.metadata.version", return_value="0.8.0"),
                patch("vs.verl_job.write_schedule"),
                patch("vs.verl_job.checkpoint", return_value=stage),
                patch("vs.verl_job._check_cursor"),
                patch(
                    "vs.verl_job.audit_scores",
                    return_value=[{"step": 1, "informative": 21}],
                ),
                patch("vs.verl_job.subprocess.run", side_effect=fake_launch),
            ):
                return run_segment(self.cfg, stage, engine, rows, 11, 0, 1)[1][0]

        with self.assertRaisesRegex(FatalError, "optimizer"):
            run("missing", missing=True)
        with self.assertRaisesRegex(FatalError, "policy"):
            run("no_listener_receipt", host=None)
        with self.assertRaisesRegex(FatalError, "policy"):
            run("external_listener", host="192.0.2.1")
        result = run("ok")
        self.assertEqual(result["updated"], 1)
        self.assertEqual(result["grad_norm"], 1.2)

    def test_checkpoint_requires_all_ranks(self):
        cp = self.root / "checkpoints/global_step_28"
        actor = cp / "actor"
        hf = actor / "huggingface"
        hf.mkdir(parents=True)
        for f in (cp / "data.pt", hf / "model.safetensors", hf / "config.json"):
            f.write_bytes(b"fixture")
        for i in range(4):
            for kind in ("model", "optim", "extra_state"):
                (actor / f"{kind}_world_size_4_rank_{i}.pt").write_bytes(b"fixture")
        self.assertEqual(checkpoint(self.root, 28, 4), cp)
        with self.assertRaises(FatalError):
            checkpoint(self.root, 28, 2)
        (actor / "optim_world_size_4_rank_2.pt").unlink()
        with self.assertRaises(FatalError):
            checkpoint(self.root, 28, 4)

    def test_small_domain_group_coverage_and_reuse(self):
        def rows(arm):
            return frames_for_stage(
                self.root,
                self.team,
                self.manifest,
                dict(arm=arm, rule="0", timing="first"),
                11,
                28,
                29,
                lambda: None,
            )[0]

        baseline = rows("R")
        direct = rows("Direct")
        with patch.object(
            self.team, "prefix", side_effect=AssertionError("recomputed shared state")
        ):
            self.assertEqual(rows("U").keys(), baseline.keys())
            direct0 = rows("Direct0")
        self.assertEqual(len(baseline), 24)
        self.assertEqual(
            {v["frame"]["key"] for v in baseline.values()}, set(self.manifest["T"])
        )
        self.assertEqual(
            [x["split"] for x in direct.values()], ["T"] * 18 + ["P"] * 3 + ["Q"] * 3
        )
        for ix, row in direct.items():
            self.assertEqual(row["frame"], direct0[ix]["frame"])
            if row["split"] == "T":
                self.assertEqual(row["frame"], baseline[ix]["frame"])
            with patch.object(self.team, "finish", wraps=self.team.finish) as finish:
                evaluate(self.team, row["frame"], "draft only", row)
                self.assertEqual(finish.call_args.kwargs["native"], row["split"] != "T")
        with self.assertRaises(ValueError):
            evaluate(self.team, {}, "", dict(arm="R", split="V"))

    def test_direct_matched_schedule(self):
        task = {
            "arm": "DirectMatched",
            "timing": "first",
            "rule": "0",
            "native_groups": 3,
        }
        rows, _ = frames_for_stage(
            self.root, self.team, self.manifest, task, 11, 28, 29, lambda: None
        )
        self.assertEqual(
            [r["split"] for r in rows.values()], ["T"] * 18 + ["P"] * 3 + ["Q"] * 3
        )
        self.assertEqual({r["native_groups"] for r in rows.values()}, {3})

    def test_no_fabricated_handoff(self):
        with patch.object(self.team, "prefix", return_value={"Y": 0}):
            with self.assertRaises(FatalError):
                _prefixes(
                    self.root, self.team, ["t"], "first", 11, 3, "T", 24, lambda: None
                )

    def test_scores_require_exact_groups(self):
        for sub in ("frames", "scores"):
            (self.root / sub).mkdir()
        for i in range(BATCH):
            (self.root / "frames" / f"{i}.json").write_text(
                json.dumps(dict(index=i, fixture=True))
            )
            for j in range(GROUP):
                compute_score(
                    "vs_delegation", str(j), "", dict(index=i, run=str(self.root))
                )
        self.assertEqual(audit_scores(self.root, 0, 1)[0]["informative"], 24)
        compute_score("vs_delegation", "extra", "", dict(index=0, run=str(self.root)))
        with self.assertRaises(FatalError):
            audit_scores(self.root, 0, 1)


@unittest.skipUnless(importlib.util.find_spec("verl"), "requires veRL 0.8")
class Native(unittest.TestCase):
    def test_preflight_checks_identical_slots_but_reports_hardware_variation(self):
        import torch
        from safetensors.torch import save_file

        from vs.verl_job import preflight

        segments = []

        def export(cfg, stage, engine, rows, seed, start, end, prior):
            segments.append((start, end))
            self.assertEqual(set(rows), set(range(start * BATCH, end * BATCH)))
            self.assertEqual(bool(start), bool(prior))
            save_file({"x": torch.tensor([len(segments)])}, stage / "model.safetensors")
            (stage / "scores").mkdir()
            for ix in rows:
                for j in range(GROUP):
                    (stage / "scores" / f"{ix}-{j}.json").write_text(
                        json.dumps({"index": ix, "body": str(j + len(segments))})
                    )
            (stage / "command.json").write_text(
                json.dumps(command(cfg, stage, end, seed))
            )
            return stage, []

        with (
            tempfile.TemporaryDirectory() as td,
            patch("vs.verl_job.run_segment", side_effect=export),
        ):
            report = preflight(
                {"actor_gpus": 4, "gpus_per_job": 8, "model": "/fixture"},
                Path(td),
                Mock(),
                lambda: None,
            )
        self.assertEqual(segments, [(0, 1), (1, 2), (0, 2)])
        self.assertTrue(report["resumed"])
        self.assertFalse(report["same_bodies"])
        self.assertFalse(report["same_tensors"])

    def test_preflight_rejects_metadata_only_change(self):
        import torch
        from safetensors.torch import save_file

        from vs.verl_job import preflight

        def export(cfg, stage, engine, rows, seed, start, end, prior):
            (stage / "config.json").write_text(json.dumps({"step": end}))
            save_file(
                {"x": torch.tensor([1.0])},
                stage / "model.safetensors",
                metadata={"step": str(end)},
            )
            return stage, []

        with (
            tempfile.TemporaryDirectory() as td,
            patch("vs.verl_job.run_segment", side_effect=export),
            self.assertRaisesRegex(FatalError, "no change"),
        ):
            preflight(
                {"actor_gpus": 4, "gpus_per_job": 8}, Path(td), Mock(), lambda: None
            )

    def test_native_recipe_resume_and_rewards(self):
        import ray
        from hydra import compose, initialize_config_module
        from torchdata.stateful_dataloader import StatefulDataLoader
        from verl.experimental.reward_loop.reward_loop import migrate_legacy_reward_impl
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler
        from verl.trainer.ppo.reward import get_custom_reward_fn
        from verl.utils.config import validate_config
        from verl.utils.dataset.rl_dataset import collate_fn

        # Use separate schedules, the second begins exactly at the saved cursor.
        with (
            tempfile.TemporaryDirectory() as tmp,
            initialize_config_module("verl.trainer.config", version_base=None),
        ):
            prior = None
            for segment, step in enumerate((256, 257, 257)):
                stage = Path(tmp) / str(segment)
                stage.mkdir()
                ids = range((step - 1) * BATCH, step * BATCH)
                rows = {
                    i: dict(
                        index=i,
                        fixture=True,
                        prompt=[dict(role="user", content=f"draft {i}")],
                    )
                    for i in ids
                }
                write_schedule(stage, rows, step - 1, step)
                argv = command(
                    dict(model="/offline/dummy", actor_gpus=4),
                    stage,
                    step,
                    11,
                    None if prior is None else "/offline/global_step_256",
                    stream="trial:256:1" if segment == 2 else None,
                )
                c = migrate_legacy_reward_impl(
                    compose("ppo_trainer", overrides=argv[3:])
                )
                validate_config(c, use_reference_policy=True, use_critic=False)
                self.assertEqual(c.actor_rollout_ref.actor.rollout_n, 8)
                env = c.ray_kwargs.ray_init.runtime_env.env_vars
                self.assertEqual(env.VERL_USE_EXTERNAL_MODULES, "vs.verl_backend")
                self.assertTrue(all(isinstance(value, str) for value in env.values()))
                ds = create_rl_dataset(c.data.train_files, c.data, None, None)
                loader = StatefulDataLoader(
                    ds,
                    batch_size=BATCH,
                    collate_fn=collate_fn,
                    drop_last=True,
                    num_workers=0,
                    sampler=create_rl_sampler(c.data, ds),
                )
                if prior is not None:
                    loader.load_state_dict(prior)
                stream = iter(loader)
                if prior is None:
                    for _ in range(step - 1):
                        next(stream)
                first = next(stream)
                if prior is None:
                    prior = loader.state_dict()
                    import torch

                    from vs.verl_job import _check_cursor

                    torch.save(prior, stage / "data.pt")
                    _check_cursor(stage, step)
                    with self.assertRaisesRegex(FatalError, "cursor"):
                        _check_cursor(stage, step - 1)
                self.assertEqual(list(first["index"]), list(ids))
                cb = get_custom_reward_fn(c)
                self.assertIsInstance(
                    cb("vs_delegation", "fixture", "", first["extra_info"][0]), float
                )
            self.assertFalse(ray.is_initialized())
