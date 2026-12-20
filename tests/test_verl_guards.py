"""Exercise the veRL worker extension on CPU tensors only, no Ray or model."""

import asyncio
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if not importlib.util.find_spec("verl"):
    raise unittest.SkipTest("requires veRL 0.8")

import numpy as np
import torch
from tensordict import TensorDict
from verl import DataProto
from verl.experimental.agent_loop.agent_loop import AgentLoopWorker, get_trajectory_info
from verl.trainer.ppo import ray_trainer
from verl.utils import attention_utils
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine
from verl.workers.utils.padding import left_right_2_no_padding

from vs.verl_job import BATCH, GROUP


# Load the same extension as the training subprocess.
def setUpModule():
    # Keep the stock API available for the independent native recipe tests.
    for target, attr in (
        (AgentLoopWorker, "_run_agent_loop"),
        (ray_trainer, "compute_advantage"),
        (attention_utils, "_get_attention_functions"),
        (FSDPEngine, "optimizer_step"),
        (FSDPEngine, "load_checkpoint"),
    ):
        unittest.addModuleCleanup(setattr, target, attr, getattr(target, attr))

    import vs.verl_backend  # noqa: F401


class Contracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        env = patch.dict(
            os.environ,
            VS_ENGINE_DIR=tmp.name,
            VS_ENGINE_START="28",
            VS_STAGE_SEED="12345",
        )
        env.start()
        self.addCleanup(env.stop)

    def test_policy_listener_and_weight_client_share_loopback(self):
        import ray
        from verl.workers.rollout import utils

        from vs import verl_backend

        opened = []

        class FakeListener:
            def __init__(self, config):
                opened.append((config.host, config.port))

            async def serve(self):
                pass

            async def get_port(self):
                return 53123

        class Policy:
            nnodes, node_rank, replica_rank = 1, 0, 2
            _disaggregation_role = "null"
            _server_address = "192.0.2.1"

            async def launch_server(self, master_address=None, master_port=None):
                args = SimpleNamespace(host="127.0.0.1")
                self._server_port, self._server_task = await module.run_uvicorn(
                    SimpleNamespace(), args, self._server_address
                )

            def get_server_address(self):
                return self._server_address, self._server_port

        module = SimpleNamespace(SGLangHttpServer=Policy, run_uvicorn=utils.run_uvicorn)
        original = ray.util.get_node_ip_address
        verl_backend._loopback_sglang(module)
        with patch.object(utils, "_UvicornServerAutoPort", FakeListener):
            server = Policy()
            asyncio.run(server.launch_server(master_address=None, master_port=None))
            self.assertEqual(opened, [("127.0.0.1", 0)])
            self.assertEqual(server.get_server_address(), ("127.0.0.1", 53123))
            self.assertIs(ray.util.get_node_ip_address, original)
            self.assertEqual(
                json.loads((self.folder / "policy-2.json").read_text()),
                {"host": "127.0.0.1", "port": 53123},
            )
            for setting in (dict(nnodes=2), dict(_disaggregation_role="prefill")):
                invalid = Policy()
                vars(invalid).update(setting)
                with self.assertRaisesRegex(RuntimeError, "single-node"):
                    asyncio.run(invalid.launch_server())
            with self.assertRaisesRegex(RuntimeError, "loopback"):
                asyncio.run(
                    module.run_uvicorn(
                        SimpleNamespace(), SimpleNamespace(host="127.0.0.1"), "0.0.0.0"
                    )
                )
            self.assertEqual(len(opened), 1)

    def test_native_padding_without_flash_attn_2(self):
        mask = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 0]])
        td = TensorDict(
            {
                "input_ids": torch.arange(8).reshape(2, 4),
                "attention_mask": mask,
                "response_mask": mask[:, -2:],
                "position_ids": torch.tensor([[0, 0, 1, 2], [0, 1, 2, 0]]),
            },
            batch_size=[2],
        )
        x = torch.randn(2, 4, 2, requires_grad=True)
        with patch.dict(sys.modules, {"flash_attn.bert_padding": None}):
            result = left_right_2_no_padding(td)
            self.assertEqual(result["input_ids"].values().tolist(), [1, 2, 3, 4, 5, 6])
            y, ix, cu, *_ = attention_utils.unpad_input(x, mask)
            self.assertEqual(cu.tolist(), [0, 3, 6])
            z = attention_utils.pad_input(y, ix, 2, 4)
            torch.testing.assert_close(z, x * mask[..., None])
            z.sum().backward()
            torch.testing.assert_close(x.grad, mask[..., None].expand_as(x).float())

    def batch(self):
        # The trainer may reorder complete samples for data parallelism.
        ids = np.tile(np.arange(672, 696), GROUP)
        draws = np.arange(len(ids)) // BATCH
        meta = {
            "uid": np.array([str(i) for i in ids], dtype=object),
            "extra_info": np.array([{"index": i} for i in ids], dtype=object),
            "vs_seed": 12345 + ids * GROUP + draws,
        }
        scores = torch.zeros((len(ids), 4))
        scores[:, 1] = torch.tensor(
            [
                (0.85, 0.9025, 0.0, 1.0)[i % 4] if i < 676 else float(j % 2)
                for i, j in zip(ids, draws, strict=True)
            ]
        )
        mask = torch.zeros_like(scores, dtype=torch.long)
        mask[:, :2] = 1
        return DataProto.from_dict(
            tensors={"token_level_rewards": scores, "response_mask": mask},
            non_tensors=meta,
        )

    def test_full_native_batch_ties_and_mask(self):
        data = self.batch()
        out = ray_trainer.compute_advantage(data, adv_estimator="grpo", num_repeat=8)
        a = out.batch["advantages"]
        self.assertEqual(a.dtype, torch.float32)
        self.assertEqual(out.batch["token_level_rewards"].dtype, torch.float32)
        self.assertEqual(torch.count_nonzero(a.reshape(8, 24, 4)[:, :4]), 0)
        self.assertEqual(torch.count_nonzero(a[:, 2:]), 0)
        self.assertTrue(torch.equal(out.batch["returns"], a))
        expected = torch.tensor([0.0, 1.0] * 4)
        expected = (expected - 0.5) / (expected.std() + 1e-6)
        torch.testing.assert_close(a[4::24, 0], expected)
        audit = json.loads((self.folder / "batch-29.json").read_text())
        self.assertEqual(audit["informative"], 20)
        self.assertEqual(audit["tokens"], 384)

    def test_sampling_reuse_rejected_after_reordering(self):
        data = self.batch()
        seeds = data.non_tensor_batch["vs_seed"]
        seeds[0] = seeds[24]
        with self.assertRaisesRegex(RuntimeError, "seed"):
            ray_trainer.compute_advantage(data, adv_estimator="grpo", num_repeat=8)

    def test_after_256_all_192_draws_use_the_absolute_slot(self):
        from vs.verl_backend import _seed

        for base in (2**30 - 1, 2**31 - 1):
            with patch.dict(os.environ, VS_STAGE_SEED=str(base)):
                draws = {
                    _seed(i, j)
                    for i in range(256 * BATCH, 257 * BATCH)
                    for j in range(GROUP)
                }
                self.assertEqual(len(draws), BATCH * GROUP)
                self.assertEqual({x // 2**30 for x in draws}, {base // 2**30})
                with self.assertRaisesRegex(RuntimeError, "index"):
                    _seed(2**30 // GROUP, 0)

    def test_rank_resume_needs_rng_scheduler_and_adam_moments(self):
        class Manager:
            should_load_model = should_load_optimizer = should_load_extra = True
            restore_rng = True

            def load_rng_state(self, rng):
                self.loaded = True

            def load_checkpoint(self, **kwargs):
                if self.restore_rng:
                    self.load_rng_state(dict(cpu=1, cuda=2, numpy=3, random=4))

        def restore(epoch=28, rng=True, adam=28, moments=True):
            param = torch.tensor([0.5])
            record = dict(step=torch.tensor(adam), exp_avg=param)
            if moments:
                record["exp_avg_sq"] = param
            manager = Manager()
            manager.restore_rng = rng
            engine = SimpleNamespace(
                checkpoint_manager=manager,
                optimizer=SimpleNamespace(state={param: record}),
                lr_scheduler=SimpleNamespace(last_epoch=epoch),
                _is_offload_param=False,
                _is_offload_optimizer=False,
            )
            with patch("torch.distributed.barrier"):
                FSDPEngine.load_checkpoint(
                    engine, "snapshot", del_local_after_load=False
                )
            return engine

        for kw in (dict(epoch=0), dict(rng=False), dict(adam=0), dict(moments=False)):
            with self.subTest(kw=kw), self.assertRaisesRegex(RuntimeError, "resume"):
                restore(**kw)
        self.assertEqual(restore()._vs_step, 28)

    def test_worker_delivers_unique_request_seeds(self):
        async def check():
            worker = object.__new__(AgentLoopWorker)
            observed = []

            class Stub:
                async def run(self, params, **kw):
                    observed.append(params.get("sampling_seed"))
                    return SimpleNamespace(extra_fields={})

            async def process(out, *args, **kwargs):
                return out

            worker._agent_loop_postprocess = process
            worker.config = SimpleNamespace(data={})
            worker.llm_client = worker.tokenizer = worker.processor = None
            worker.dataset_cls = worker.tools = None
            with patch("hydra.utils.instantiate", return_value=Stub()):
                for first in range(672, 696, 6):
                    indices = np.repeat(np.arange(first, first + 6), 8).tolist()
                    rows = await get_trajectory_info(29, indices, False)
                    for tr in rows:
                        out = await worker._run_agent_loop(
                            {},
                            tr,
                            agent_name="single_turn_agent",
                            trace=False,
                            extra_info={"index": tr["sample_index"]},
                        )
                        self.assertIsNotNone(observed[-1])
                        self.assertEqual(out.extra_fields["vs_seed"], observed[-1])
                with self.assertRaisesRegex(RuntimeError, "slots"):
                    await worker._run_agent_loop(
                        {},
                        {
                            "step": 30,
                            "sample_index": 672,
                            "rollout_n": 0,
                            "validate": False,
                        },
                        agent_name="single_turn_agent",
                        trace=False,
                        extra_info={"index": 672},
                    )
            self.assertEqual(len(set(observed)), 192)
            self.assertEqual(observed[0], 12345 + 672 * 8)

        asyncio.run(check())

    def test_nonfinite_optimizer_skip_is_fatal(self):
        module = SimpleNamespace(parameters=list)

        class NoStep:
            def zero_grad(self):
                pass

            def register_step_post_hook(self, fn):
                return SimpleNamespace(remove=lambda: None)

        # Only the non-finite branch runs. No actual optimizer or training.
        engine = SimpleNamespace(
            optimizer_config=SimpleNamespace(clip_grad=1.0),
            module=module,
            optimizer=NoStep(),
            _qat_enabled=False,
            _vs_step=28,
            rank=0,
        )
        with (
            patch(
                "torch.nn.utils.clip_grad_norm_",
                return_value=torch.tensor(float("inf")),
            ),
            self.assertRaisesRegex(RuntimeError, "optimizer"),
        ):
            FSDPEngine.optimizer_step(engine)
        self.assertFalse(list(self.folder.glob("rank*")))

    def test_rank_receipt_only_after_exactly_one_completed_step(self):
        class Stub:
            callbacks = 0

            def register_step_post_hook(self, fn):
                self.callback = fn
                return SimpleNamespace(remove=lambda: None)

            def step(self):
                for _ in range(self.callbacks):
                    self.callback()

        # The stub has no parameters or update logic.
        engine = SimpleNamespace(
            optimizer_config=SimpleNamespace(clip_grad=1.0),
            module=SimpleNamespace(parameters=list),
            optimizer=Stub(),
            _qat_enabled=False,
            _vs_step=28,
            rank=3,
        )
        with patch("torch.nn.utils.clip_grad_norm_", return_value=torch.tensor(0.5)):
            for n in (0, 2):
                engine.optimizer.callbacks = n
                with self.assertRaisesRegex(RuntimeError, "optimizer"):
                    FSDPEngine.optimizer_step(engine)
            self.assertFalse(list(self.folder.glob("rank*")))
            engine.optimizer.callbacks = 1
            for step in (29, 30):
                self.assertEqual(FSDPEngine.optimizer_step(engine), 0.5)
                row = json.loads((self.folder / f"rank-3-{step}.json").read_text())
                self.assertEqual(row["grad_norm"], 0.5)
