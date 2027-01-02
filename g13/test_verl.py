"""Network-free checks of the actual 0.8 data flow. Model RPCs are test doubles."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from contextlib import ExitStack
import torch
import hydra
from vs import verl_backend  # noqa: F401  # installs the same process hooks as a training worker
from verl.trainer.ppo import ray_trainer as rt
from verl.utils.config import validate_config
from verl.experimental.reward_loop.reward_loop import migrate_legacy_reward_impl
from verl.utils import tensordict_utils as tu
from . import plan, manager, train


class DummyGroup:
    def __init__(self):
        self.updates = 0

    def compute_log_prob(self, data):
        x = data["input_ids"].values().float()
        probs = -torch.ones_like(x) * (1 + float((x == 81).any()))
        return tu.get_tensordict(
            tensor_dict={"log_probs": probs, "entropy": -probs},
            non_tensor_dict={"metrics": {"mfu": 0.0}},
        )

    def update_actor(self, data):
        bs = data["response_mask"].shape[0]
        assert tu.get_non_tensor_data(data, "mini_batch_size", None) == bs
        assert bs == tu.get_non_tensor_data(data, "global_batch_size", None)
        assert bs % plan.RANKS == 0
        assert data["advantages"].abs().sum() > 0
        assert torch.all(data["advantages"][~data["response_mask"].bool()] == 0)
        assert not (data["input_ids"].values() == 81).any()
        self.updates += 1
        return tu.get_tensordict(tensor_dict={}, non_tensor_dict={"metrics": {"mfu": 0.0}})


def dummy_rolls():
    rows = []
    for i in range(plan.BATCH * plan.GROUP):
        score = i % 2
        steps = []
        for j in range(1 + int(i % 3 == 0 or i == 1)):
            steps.append(
                dict(
                    prompt=[7, 8],
                    action=[42] * (1 + i % 2),
                    valid=True,
                    messages=[{"role": "user", "content": "Q"}],
                    future="receipt" if j == 0 else "",
                    group=str(i // plan.GROUP),
                    target=score,
                    state=str(j),
                    progress=score,
                )
            )
        if len(steps) == 1:
            steps[0]["future"] = ""
        rows.append(dict(uid=str(i // plan.GROUP), score=score, turns=steps, initial=0.0, cost={}))
    return rows


class VerLTest(unittest.TestCase):
    def config(self, folder, credit):
        with hydra.initialize_config_module("verl.trainer.config", version_base=None):
            args = train.command(folder, folder, Path("/no-weights"), credit)
            cfg = migrate_legacy_reward_impl(hydra.compose("ppo_trainer", overrides=args[3:]))
            validate_config(cfg, use_reference_policy=True, use_critic=False)
            self.assertEqual(
                cfg.actor_rollout_ref.rollout.agent.agent_loop_manager_class, "g13.manager.Manager"
            )
            return cfg

    def test_live_fit_driver(self):
        import pyarrow.parquet as pq
        import ray

        self.assertFalse(ray.is_initialized())
        for method in plan.BASE[1:]:
            with (
                self.subTest(method=method),
                tempfile.TemporaryDirectory() as name,
                ExitStack() as stack,
            ):
                folder = Path(name)
                train.parquet(folder)
                info = pq.read_table(folder / "schedule.parquet").to_pylist()
                self.assertEqual(len(info), plan.BATCH * plan.STEPS)
                cfg = self.config(folder, method)
                trainer = rt.RayPPOTrainer.__new__(rt.RayPPOTrainer)
                trainer.config = cfg
                trainer.total_training_steps = 1
                trainer.resource_pool_manager = SimpleNamespace(get_n_gpus=lambda: plan.RANKS)
                trainer.use_rm = trainer.use_critic = trainer.use_reference_policy = False
                trainer.actor_rollout_wg = DummyGroup()
                trainer._dump_executor = SimpleNamespace(_shutdown=False)
                trainer.checkpoint_manager = SimpleNamespace(
                    update_weights=lambda *_: None, sleep_replicas=lambda: None
                )
                for k in (
                    "_load_checkpoint",
                    "_save_checkpoint",
                    "_shutdown_dump_executor",
                    "_start_profiling",
                    "_stop_profiling",
                ):
                    setattr(trainer, k, lambda *a, **kw: None)
                trainer.train_dataloader = [
                    {
                        "dummy_tensor": torch.zeros(plan.BATCH, 1),
                        "extra_info": manager.objects(
                            [row["extra_info"] for row in info[: plan.BATCH]]
                        ),
                    }
                ]

                def template(msgs, **opts):
                    return [7, 8, 81 if "receipt" in msgs[0]["content"] else 80]

                tok = SimpleNamespace(pad_token_id=0, apply_chat_template=template)
                mgr = manager.Manager(
                    {"credit": method}, None, SimpleNamespace(tokenizer=tok), folder
                )

                async def collect(first):
                    self.assertEqual(first, 0)
                    return dummy_rolls()

                mgr.collect = collect
                trainer.async_rollout_manager = mgr
                for obj, key in [
                    (rt.RayPPOTrainer, "_balance_batch"),
                    (rt.RayPPOTrainer, "_update_actor"),
                    (rt, "compute_advantage"),
                ]:
                    stack.enter_context(patch.object(obj, key, getattr(obj, key)))
                stack.enter_context(patch.object(rt.RayPPOTrainer, "_g13", False, create=True))
                mgr.install(rt)
                with patch("verl.utils.tracking.Tracking"):
                    trainer.fit()
                self.assertEqual(trainer.actor_rollout_wg.updates, 1)
                stats = json.loads((folder / "batch-1.json").read_bytes())
                self.assertEqual(stats["turns"], 65)
                if method == "ocsd":
                    self.assertGreater(stats["changed_turns"], 0)
        self.assertFalse(ray.is_initialized())


if __name__ == "__main__":
    unittest.main()
