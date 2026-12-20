"""CPU verification of the actual veRL 0.8 rollout, GRPO and loss APIs on invented tokens."""

import unittest
import importlib.util

if not importlib.util.find_spec("verl"):
    raise unittest.SkipTest("requires the veRL training environment")
from types import SimpleNamespace
from omegaconf import OmegaConf
from verl import DataProto
from verl.experimental.agent_loop.agent_loop import DictConfigWrap, AgentLoopWorker
from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop
from verl.experimental.reward_loop.reward_manager.naive import NaiveRewardManager
from verl.workers.rollout.replica import TokenOutput
from verl.trainer.ppo.reward import extract_reward
from verl.trainer.ppo.ray_trainer import compute_advantage
import asyncio
import numpy as np
import torch
import ray
from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput
from verl.workers.config.actor import ActorConfig
from verl.workers.utils.losses import ppo_loss
from verl.utils import tensordict_utils as tu


class PadOnly:
    pad_token_id = 0

    def pad(self, item, padding, max_length, return_tensors, return_attention_mask):
        x = item["input_ids"]
        n = max_length - len(x)
        assert n >= 0
        direction = self.padding_side == "left"

        def pad(y):
            return torch.tensor([0] * n + y if direction else y + [0] * n)

        return dict(input_ids=pad(x), attention_mask=pad([1] * len(x)))


async def loss_check(n=8, repeats=1):
    # Isolate installed veRL postprocessing. Omit server and multimodal initialization.
    worker = object.__new__(AgentLoopWorker)
    worker.tokenizer = PadOnly()
    worker.processor = None
    worker.distillation_enabled = False
    worker.reward_loop_worker_handles = None
    worker.mm_processor_kwargs = {}
    worker.rollout_config = SimpleNamespace(prompt_length=6, response_length=5)
    ids, outputs, masks, rewards, grad_mask = [], [], [], [], []
    for j in range(n):
        for group in range(
            2
        ):  # interleave groups to test UID rather than contiguous chunks
            uid = f"draw-{group}"
            prefix = [51, 52, 53] + [59] * group
            body = [11 + j] * (1 + j % 3) + [2]  # include EOS
            score = 0.5 if group else (j + 1) / (n + 2)
            suffixes = [score] if repeats == 1 else [score - 0.05, score + 0.05]
            out = AgentLoopOutput(
                prompt_ids=prefix,
                response_ids=body,
                response_mask=[1] * len(body),
                reward_score=sum(suffixes) / repeats,
                metrics=AgentLoopMetrics(),
                extra_fields={},
            )
            outputs.append(
                await worker._agent_loop_postprocess(out, validate=False, raw_prompt=[])
            )
            ids.append(uid)
            masks.append([1] * len(body) + [0] * (5 - len(body)))
            rewards.append(score)
            # Causal shift. Last prompt position predicts the first action token.
            grad_mask.extend([0] * (len(prefix) - 1) + [1] * len(body) + [0])
    batch = worker._postprocess(
        outputs, input_non_tensor_batch={"uid": np.array(ids, dtype=object)}
    )
    data = batch.batch
    mask = torch.tensor(masks)
    assert torch.equal(data["response_mask"], mask)
    r = torch.tensor(rewards)
    expected = torch.zeros_like(data["rm_scores"])
    expected[torch.arange(2 * n), mask.sum(-1) - 1] = r
    torch.testing.assert_close(data["rm_scores"], expected)
    data["token_level_rewards"] = data["rm_scores"].clone()
    batch = compute_advantage(
        batch, adv_estimator="grpo", num_repeat=n, norm_adv_by_std_in_grpo=True
    )
    data = batch.batch
    a = data["advantages"]
    pred = torch.zeros_like(r)
    pred[::2] = (r[::2] - r[::2].mean()) / (r[::2].std() + 1e-6)
    torch.testing.assert_close(a, pred[:, None] * mask)
    data["old_log_probs"] = torch.full_like(a, -1.0)
    data["ref_log_prob"] = torch.full_like(a, -1.2)
    for k, v in dict(
        dp_size=1, batch_num_tokens=int(mask.sum()), global_batch_size=2 * n
    ).items():
        tu.assign_non_tensor_data(data, k, v)
    for kl in [False, True]:
        config = ActorConfig(
            strategy="fsdp2",
            rollout_n=n,
            ppo_mini_batch_size=2,
            ppo_micro_batch_size_per_gpu=1,
            use_kl_loss=kl,
            kl_loss_type="low_var_kl",
            kl_loss_coef=0.001,
        )
        logp = torch.full(
            (int(data["attention_mask"].sum()),), -1.0, requires_grad=True
        )
        loss, metrics = ppo_loss(config, {"log_probs": logp}, data)
        (g,) = torch.autograd.grad(loss, logp)
        keep = torch.tensor(grad_mask).bool()
        assert torch.isfinite(g).all() and (g[~keep] == 0).all()
        valid_grad = g[keep]
        target = (
            -a[mask.bool()] + (0.001 * (1 - np.exp(-0.2)) if kl else 0.0)
        ) / mask.sum()
        torch.testing.assert_close(valid_grad, target, rtol=1e-5, atol=1e-8)
        assert ("kl_loss" in metrics) == kl
        assert (
            (valid_grad[a[mask.bool()] == 0] != 0).all()
            if kl
            else (valid_grad[a[mask.bool()] == 0] == 0).all()
        )
    print(
        f"PASS G={n} K={repeats} suffixes={2 * n * repeats} rows={len(ids)} valid_tokens={int(mask.sum())} uid+reward_position+GRPO+mask+KL"
    )


class ToyTokenizer(PadOnly):
    def apply_chat_template(self, messages, add_generation_prompt, **kwargs):
        return (
            [50]
            + [int(m["content"] or 0) + 51 for m in messages]
            + [55] * int(add_generation_prompt)
        )

    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens and ids.tolist()[-1] == 2
        return str(int(ids[0]) - 20)


class ToyServer:
    def __init__(self):
        self.seen = {}

    async def generate(self, request_id, prompt_ids, sampling_params, **kwargs):
        key = tuple(prompt_ids)
        i = self.seen.get(key, 0)
        self.seen[key] = i + 1
        assert 0 <= i < 8 and sampling_params["temperature"] == 1.0
        return TokenOutput(token_ids=[20 + i, 2], log_probs=[-2.0, -1.0])


async def score(data_source, solution_str, ground_truth, extra_info):
    # Synthetic stand-in for one frozen continuation in a fresh state.
    assert ground_truth == "" and data_source == "synthetic"
    slot = extra_info["snapshot"]
    k = int(solution_str)
    assert slot in range(24) and k in range(8)
    return dict(score=(k if slot % 2 == 0 else 7 - k) / 7, snapshot_id=slot)


async def check():
    config = OmegaConf.create(
        dict(
            data={},
            actor_rollout_ref=dict(rollout=dict(prompt_length=6, response_length=4)),
        )
    )
    tok = ToyTokenizer()
    server = ToyServer()
    loop = SingleTurnAgentLoop(
        DictConfigWrap(config), server, tok, None, object, DictConfigWrap(config.data)
    )
    reward = NaiveRewardManager(config, tok, score)
    # No Ray actors. The .remote call is replaced by a direct async call.
    worker = object.__new__(AgentLoopWorker)
    worker.tokenizer = tok
    worker.processor = None
    worker.distillation_enabled = False
    worker.reward_loop_worker_handles = [
        SimpleNamespace(compute_score=SimpleNamespace(remote=reward.run_single))
    ]
    worker.mm_processor_kwargs = {}
    worker.rollout_config = config.actor_rollout_ref.rollout
    draw = DataProto.from_dict(
        tensors={"dummy": torch.arange(24)},
        non_tensors={"uid": np.array([f"draw-{i}" for i in range(24)], dtype=object)},
    )
    rep = draw.repeat(repeat_times=8, interleave=True)

    async def one(i):
        kw = dict(
            raw_prompt=[{"role": "user", "content": str(i)}],
            extra_info={"snapshot": i},
            data_source="synthetic",
            reward_model={"ground_truth": ""},
        )
        out = await loop.run({"temperature": 1.0}, **kw)
        assert out.reward_score is None
        return await worker._agent_loop_postprocess(out, False, **kw)

    outputs = await asyncio.gather(*(one(int(i)) for i in rep.batch["dummy"]))
    batch = rep.union(worker._postprocess(outputs))
    assert server.seen == {(50, 51 + i, 55): 8 for i in range(24)}
    assert batch.non_tensor_batch["uid"].tolist() == [
        f"draw-{i}" for i in range(24) for _ in range(8)
    ]
    vals, extra = extract_reward(batch)
    assert list(extra["snapshot_id"]) == [i for i in range(24) for _ in range(8)]
    assert batch.batch["response_mask"].tolist() == [[1, 1, 0, 0]] * 192
    assert batch.batch["rollout_log_probs"].tolist() == [[-2.0, -1.0, 0.0, 0.0]] * 192
    assert torch.count_nonzero(vals[:, [0, 2, 3]]) == 0
    ranks = batch.batch["responses"][:, 0] - 20
    for start in range(0, 192, 8):
        assert sorted(ranks[start : start + 8].tolist()) == list(range(8))
    result = ranks.clone()
    flip = rep.batch["dummy"] % 2 == 1
    result[flip] = 7 - result[flip]
    torch.testing.assert_close(vals[:, 1], result.float() / 7.0)
    batch.batch["token_level_rewards"] = vals
    compute_advantage(batch, adv_estimator="grpo", num_repeat=8)
    adv = batch.batch["advantages"]
    assert torch.equal(torch.sign(adv[:, 0]), torch.sign(result - 3.5))
    assert torch.equal(adv[:, 0], adv[:, 1]) and torch.count_nonzero(adv[:, 2:]) == 0
    assert not ray.is_initialized()
    print(
        "PASS stock SingleTurnAgentLoop -> async NaiveRewardManager -> extract_reward -> GRPO"
    )
    print(
        "24 states, 8 draws each, one toy callback per action, opposite rewards, IDs aligned, EOS and logprobs preserved."
    )
    print(
        "Simulated tokenizer, generation, environment and remote transport. No GPU, model, Ray cluster or optimizer."
    )


class NativeContracts(unittest.TestCase):
    def test_grpo_and_kl(self):
        asyncio.run(loss_check())

    def test_stock(self):
        asyncio.run(check())
