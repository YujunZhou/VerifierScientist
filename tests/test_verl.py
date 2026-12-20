"""Synthetic fixtures, no GPU, cluster, external service or task file required."""

import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

from vs.dispatch import FatalError
from vs.reward import evaluate, compute_score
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
            "data.train_batch_size": 24,
            "trainer.resume_mode": "resume_path",
            "actor_rollout_ref.actor.optim.lr": 1e-6,
        }.items():
            self.assertEqual(opts[key], val)
        self.assertNotIn("lora", str(argv).lower())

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
    def test_native_recipe_resume_and_rewards(self):
        from hydra import initialize_config_module, compose
        from torchdata.stateful_dataloader import StatefulDataLoader
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler
        from verl.trainer.ppo.reward import get_custom_reward_fn
        from verl.experimental.reward_loop.reward_loop import migrate_legacy_reward_impl
        from verl.utils.config import validate_config
        from verl.utils.dataset.rl_dataset import collate_fn
        import ray

        # Use separate schedules, the second begins exactly at the saved cursor.
        with (
            tempfile.TemporaryDirectory() as tmp,
            initialize_config_module("verl.trainer.config", version_base=None),
        ):
            prior = None
            for segment, step in enumerate((28, 29, 29)):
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
                    None if prior is None else "/offline/global_step_28",
                )
                c = migrate_legacy_reward_impl(
                    compose("ppo_trainer", overrides=argv[3:])
                )
                validate_config(c, use_reference_policy=True, use_critic=False)
                self.assertEqual(c.actor_rollout_ref.actor.rollout_n, 8)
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
                self.assertEqual(list(first["index"]), list(ids))
                cb = get_custom_reward_fn(c)
                self.assertIsInstance(
                    cb("vs_delegation", "fixture", "", first["extra_info"][0]), float
                )
            self.assertFalse(ray.is_initialized())
