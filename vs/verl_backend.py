"""Process-local veRL 0.8 extension loaded through VERL_USE_EXTERNAL_MODULES.

Install hooks only when each component is imported. In particular, do not
import FSDP, construct models or initialize CUDA in reward or rollout workers.
"""

import json
import math
import os
from collections import defaultdict
from functools import wraps
from pathlib import Path

from wrapt.importer import register_post_import_hook

from .servers import HOST
from .verl_job import BATCH, GROUP, SEED_RANGE


def _record(name, **payload):
    # Each rank/batch has one writer. Replays cannot overwrite earlier evidence.
    with (Path(os.environ["VS_ENGINE_DIR"]) / name).open("x") as f:
        json.dump(payload, f, allow_nan=False)


def _portable_padding(module):
    # Pure torch + einops, shipped in the pinned veRL wheel. No NPU runtime.
    from verl.utils import npu_flash_attn_utils as ops

    module._get_attention_functions = lambda: (
        ops.index_first_axis,
        ops.pad_input,
        ops.rearrange,
        ops.unpad_input,
    )


def _loopback_sglang(module):
    # veRL 0.8 passes a separate address to Uvicorn and advertises it via
    # get_server_address() for weight updates. ServerArgs.host alone is not enough.
    launch = module.SGLangHttpServer.launch_server
    serve = module.run_uvicorn

    @wraps(serve)
    async def local_listener(app, server_args, server_address):
        if server_address != HOST or server_args.host != HOST:
            raise RuntimeError("policy HTTP listener must use loopback")
        return await serve(app, server_args, server_address)

    @wraps(launch)
    async def local_policy(self, *args, **kwargs):
        if (
            self.nnodes != 1
            or self.node_rank != 0
            or self._disaggregation_role != "null"
        ):
            raise RuntimeError("expected a single-node colocated policy server")
        self._server_address = HOST
        result = await launch(self, *args, **kwargs)
        host, port = self.get_server_address()
        if host != HOST:
            raise RuntimeError("policy HTTP endpoint must advertise loopback")
        _record(f"policy-{self.replica_rank}.json", host=host, port=port)
        return result

    module.run_uvicorn = local_listener
    module.SGLangHttpServer.launch_server = local_policy


def _seed(index, draw):
    if not (0 <= index < SEED_RANGE // GROUP and 0 <= draw < GROUP):
        raise RuntimeError("invalid sample index or draw for rollout seed")
    # Preserve disjoint main/trial ranges even on wraparound. A single stage
    # contains fewer than 2**30 draws, so the offset is injective within it.
    block, base = divmod(int(os.environ["VS_STAGE_SEED"]), SEED_RANGE)
    return block * SEED_RANGE + (base + int(index) * GROUP + int(draw)) % SEED_RANGE


def _seed_rollout(module):
    original = module.AgentLoopWorker._run_agent_loop

    @wraps(original)
    async def seeded(self, sampling_params, trajectory, **kwargs):
        index = trajectory["sample_index"]
        if (
            index != kwargs["extra_info"]["index"]
            or trajectory["step"] != index // BATCH + 1
        ):
            raise RuntimeError("trajectory and reward slots disagree")
        seed = _seed(index, trajectory["rollout_n"])
        out = await original(
            self, dict(sampling_params, sampling_seed=seed), trajectory, **kwargs
        )
        out.extra_fields["vs_seed"] = seed
        return out

    module.AgentLoopWorker._run_agent_loop = seeded


def _groups(data):
    # veRL balances across ranks before GRPO. Recover groups by absolute slot,
    # and check they define the very same partition as the trainer's UIDs.
    meta = data.non_tensor_batch
    slots = defaultdict(list)
    for i, row in enumerate(meta["extra_info"]):
        slots[int(row["index"])].append(i)
    step = min(slots) // BATCH + 1
    if set(slots) != set(range((step - 1) * BATCH, step * BATCH)):
        raise RuntimeError("missing or misaligned training slots")
    uids = set()
    for slot, indices in slots.items():
        if len(indices) != GROUP or {int(meta["vs_seed"][i]) for i in indices} != {
            _seed(slot, j) for j in range(GROUP)
        }:
            raise RuntimeError("duplicate or misaligned sampling seeds")
        group = {meta["uid"][i] for i in indices}
        if len(group) != 1 or group & uids:
            raise RuntimeError("GRPO uid mismatch")
        uids.update(group)
    return step, list(slots.values())


def _grpo(module):
    import torch

    original = module.compute_advantage

    @wraps(original)
    def checked(data, adv_estimator, *args, **kwargs):
        if adv_estimator != "grpo":
            raise RuntimeError("unexpected estimator in GRPO training")
        step, groups = _groups(data)
        batch = data.batch
        rewards = batch["token_level_rewards"]
        if not torch.isfinite(rewards).all():
            raise RuntimeError("non-finite training rewards")
        # Preserve native uid grouping, unbiased sample std, epsilon and mask.
        # Compute the reductions in float64 before restoring actor precision.
        batch["token_level_rewards"] = rewards.double()
        try:
            out = original(data, adv_estimator, *args, **kwargs)
        finally:
            batch["token_level_rewards"] = rewards
        idx = torch.as_tensor(groups, device=rewards.device)
        scores = rewards.sum(-1)[idx]
        tied = scores.amax(-1) == scores.amin(-1)
        for name in ("advantages", "returns"):
            value = out.batch[name].to(rewards.dtype)
            value[idx[tied].flatten()] = 0
            if not torch.isfinite(value).all():
                raise RuntimeError("non-finite GRPO output")
            out.batch[name] = value
        mask = batch["response_mask"].bool()
        if not mask.any(dim=-1).all():
            raise RuntimeError("empty response in GRPO batch")
        _record(
            f"batch-{step}.json",
            informative=int((~tied).sum()),
            tokens=int(mask.sum()),
            mean_abs_adv=float(out.batch["advantages"][mask].abs().mean()),
        )
        return out

    module.compute_advantage = checked


def _optimizer(module):
    original = module.FSDPEngine.optimizer_step
    load = module.FSDPEngine.load_checkpoint

    @wraps(load)
    def resumed(self, *args, **kwargs):
        # The pinned manager otherwise tolerates absent RNG state. Observe
        # the actual restore without loading or copying any extra shards.
        manager = self.checkpoint_manager
        if not (
            manager.should_load_model
            and manager.should_load_optimizer
            and manager.should_load_extra
        ):
            raise RuntimeError("incomplete resume configuration")
        restore = manager.load_rng_state
        restored = False

        def checked_rng(state):
            nonlocal restored
            if not {"cpu", "cuda", "numpy", "random"} <= state.keys():
                raise RuntimeError("incomplete RNG resume state")
            restore(state)
            restored = True

        manager.load_rng_state = checked_rng
        try:
            result = load(self, *args, **kwargs)
        finally:
            manager.load_rng_state = restore
        step = int(os.environ["VS_ENGINE_START"])
        states = self.optimizer.state
        if (
            not restored
            or not states
            or self.lr_scheduler.last_epoch != step
            or any(
                not {"step", "exp_avg", "exp_avg_sq"} <= state.keys()
                or state["step"].item() != step
                or state["exp_avg"].shape != param.shape
                or state["exp_avg_sq"].shape != param.shape
                for param, state in states.items()
            )
        ):
            raise RuntimeError("incomplete optimizer, scheduler or RNG resume")
        self._vs_step = step
        return result

    @wraps(original)
    def verified(self):
        if int(os.environ["VS_ENGINE_START"]) and not hasattr(self, "_vs_step"):
            raise RuntimeError("optimizer step before resume")
        completed = 0

        def on_step(*_):
            nonlocal completed
            completed += 1

        hook = self.optimizer.register_step_post_hook(on_step)
        try:
            norm = original(self)
        finally:
            hook.remove()
        if completed != 1 or not math.isfinite(norm):
            raise RuntimeError("optimizer skipped, repeated or non-finite update")
        step = getattr(self, "_vs_step", 0) + 1
        _record(f"rank-{self.rank}-{step}.json", grad_norm=norm)
        self._vs_step = step
        return norm

    module.FSDPEngine.optimizer_step = verified
    module.FSDPEngine.load_checkpoint = resumed


register_post_import_hook(_portable_padding, "verl.utils.attention_utils")
register_post_import_hook(
    _loopback_sglang, "verl.workers.rollout.sglang_rollout.async_sglang_server"
)
register_post_import_hook(_seed_rollout, "verl.experimental.agent_loop.agent_loop")
register_post_import_hook(_grpo, "verl.trainer.ppo.ray_trainer")
register_post_import_hook(_optimizer, "verl.workers.engine.fsdp.transformer_impl")
