"""One local veRL 0.8 job. All training, GRPO and checkpoint IO belong to veRL."""

import hashlib
import json
import math
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .dispatch import FatalError, _atomic, _lock
from .rollout import dump, nonce
from .study import summarize

BATCH = 24
GROUP = 8
HORIZON = 224


def split_devices(cfg):
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    n = cfg["actor_gpus"]
    if (
        len(devices) != cfg["gpus_per_job"]
        or len(set(devices)) != len(devices)
        or not all(re.fullmatch(r"0|[1-9][0-9]*", d) for d in devices)
        or not 2 <= n < len(devices)
        or BATCH * GROUP % n
    ):
        raise FatalError("invalid veRL and frozen inference GPU split")
    return devices[:n], devices[n:]


def checkpoint(work, step, ranks):
    """Check every rank before resuming or serving a policy."""
    root = Path(work) / "checkpoints" / f"global_step_{step}"
    files = [root / "data.pt"]
    actor = root / "actor"
    hf = actor / "huggingface"
    for kind in ("model", "optim", "extra_state"):
        expected = {
            actor / f"{kind}_world_size_{ranks}_rank_{i}.pt" for i in range(ranks)
        }
        if set(actor.glob(f"{kind}_world_size_*_rank_*.pt")) != expected:
            raise FatalError(f"wrong or missing {kind} shards for {ranks} ranks")
        files.extend(expected)
    parts = sorted(hf.glob("*.safetensors"))
    if not parts:
        raise FatalError("no exported policy to evaluate")
    files += [hf / "config.json", *parts]
    if any(not f.is_file() or f.is_symlink() or not f.stat().st_size for f in files):
        raise FatalError("incomplete veRL checkpoint")
    return root


def _stage_seed(seed, end, stream):
    # The same trial stream is shared by candidates. Never alter the
    # StatefulDataLoader seed or the parent optimizer's RNG restoration.
    if stream not in (None, "trial"):
        raise FatalError("unknown sampling stream")
    base = nonce(seed, "stage", end) % (2**30)
    return base if stream is None else base + 2**30


def _engine_env(stage, end, seed, resume, stream):
    # Pass the same settings to both the local driver and each Ray worker.
    start = Path(resume).name.removeprefix("global_step_") if resume else "0"
    return {
        "VERL_USE_EXTERNAL_MODULES": "vs.verl_backend",
        "VS_ENGINE_DIR": str((Path(stage) / "engine").resolve()),
        "VS_ENGINE_START": start,
        "VS_STAGE_SEED": str(_stage_seed(seed, end, stream)),
    }


def command(cfg, stage, end, seed, resume=None, *, stream=None):
    """Port of the project's harnessaudit_v08 launcher, without legacy inputs."""
    stage = Path(stage).resolve()
    opts = {
        "+ray_kwargs.ray_init.address": "local",
        "+ray_kwargs.ray_init.include_dashboard": False,
        "ray_kwargs.ray_init.num_cpus": int(os.environ.get("CPUS_PER_JOB", "24")),
        "data.train_files": str(stage / "schedule.parquet"),
        "data.val_files": str(stage / "unused.parquet"),
        "data.train_batch_size": BATCH,
        "data.dataloader_num_workers": 0,
        "data.shuffle": False,
        "data.seed": seed,
        "data.filter_overlong_prompts": False,
        "data.truncation": "error",
        "data.return_raw_chat": True,
        "data.max_prompt_length": 8192,
        "data.max_response_length": 256,
        "+data.apply_chat_template_kwargs.enable_thinking": False,
        "reward.custom_reward_function.path": str(
            Path(__file__).with_name("reward.py").resolve()
        ),
        "reward.custom_reward_function.name": "compute_score",
        "reward.reward_manager.name": "naive",
        "reward.reward_model.enable": False,
        "algorithm.adv_estimator": "grpo",
        "algorithm.norm_adv_by_std_in_grpo": True,
        "algorithm.use_kl_in_reward": False,
        "trainer.nnodes": 1,
        "trainer.n_gpus_per_node": cfg["actor_gpus"],
        "trainer.val_before_train": False,
        "trainer.test_freq": -1,
        "trainer.total_epochs": 1,
        "trainer.total_training_steps": end,
        "trainer.save_freq": HORIZON,
        "trainer.default_local_dir": str(stage / "checkpoints"),
        "trainer.resume_mode": "resume_path" if resume else "disable",
        "trainer.del_local_ckpt_after_load": False,
        "trainer.logger": ["console"],
        "trainer.project_name": "VerifierScientist",
        "trainer.experiment_name": f"segment_{seed}_{end}",
    }
    for key, value in _engine_env(stage, end, seed, resume, stream).items():
        opts["+ray_kwargs.ray_init.runtime_env.env_vars." + key] = value
    if resume:
        opts["trainer.resume_from_path"] = str(resume)
    components = {
        "hybrid_engine": True,
        "model.path": cfg["model"],
        "model.use_fused_kernels": True,
        "actor.strategy": "fsdp2",
        "actor.fsdp_config.strategy": "fsdp2",
        "actor.fsdp_config.seed": seed,
        "actor.fsdp_config.offload_policy": False,
        "actor.fsdp_config.param_offload": False,
        "actor.fsdp_config.optimizer_offload": False,
        "actor.use_dynamic_bsz": False,
        "actor.ppo_mini_batch_size": BATCH,
        "actor.ppo_micro_batch_size_per_gpu": 1,
        "actor.ppo_max_token_len_per_gpu": 36000,
        "actor.ppo_epochs": 1,
        "actor.optim.lr": 1e-6,
        "actor.optim.lr_scheduler_type": "constant",
        "actor.optim.lr_warmup_steps_ratio": 0.0,
        "actor.clip_ratio": 0.2,
        "actor.loss_agg_mode": "token-mean",
        "actor.use_kl_loss": True,
        "actor.kl_loss_type": "low_var_kl",
        "actor.kl_loss_coef": 0.001,
        "actor.entropy_coeff": 0.0,
        "actor.checkpoint.save_contents": ["model", "optimizer", "extra", "hf_model"],
        "actor.checkpoint.load_contents": ["model", "optimizer", "extra"],
        "ref.log_prob_use_dynamic_bsz": False,
        "ref.log_prob_micro_batch_size_per_gpu": 1,
        "ref.fsdp_config.param_offload": True,
        "ref.fsdp_config.model_dtype": "bf16",
        "rollout.name": "sglang",
        "rollout.n": GROUP,
        "rollout.temperature": 1.0,
        "rollout.tensor_model_parallel_size": 1,
        "rollout.log_prob_use_dynamic_bsz": False,
        "rollout.log_prob_micro_batch_size_per_gpu": 1,
        "rollout.max_model_len": 32768,
        "rollout.gpu_memory_utilization": 0.30,
        "rollout.enforce_eager": True,
        "rollout.agent.default_agent_loop": "single_turn_agent",
        "rollout.agent.num_workers": 4,
        "rollout.multi_turn.enable": False,
    }
    opts.update({"actor_rollout_ref." + k: v for k, v in components.items()})
    opts["+actor_rollout_ref.model.override_config.attn_implementation"] = "sdpa"
    sglang = "+actor_rollout_ref.rollout.engine_kwargs.sglang."
    opts[sglang + "random_seed"] = _stage_seed(seed, end, stream)
    opts[sglang + "enable_deterministic_inference"] = True
    return [
        sys.executable,
        "-m",
        "verl.trainer.main_ppo",
        *[k + "=" + json.dumps(v) for k, v in opts.items()],
    ]


def _prefixes(cache, team, keys, timing, seed, step, part, need, check):
    """Cache natural pre-action states across rules. No outcome-based selection."""
    cache.mkdir(parents=True, exist_ok=True)
    stem = f"{timing}.{seed}.{step}.{part}"
    path = cache / (stem + ".json")
    with _lock(cache / (stem + ".lock")):
        if not path.exists():

            def draw(pair):
                i, key = pair
                return team.prefix(
                    key, nonce(seed, step, part, "prefix", i, key), timing
                )

            hits = []
            total = 0
            # Balance task draws including misses. A task need never delegate.
            with ThreadPoolExecutor(max_workers=16) as pool:
                for cycle in range(12):
                    check()
                    order = random.Random(nonce(seed, part, step, cycle)).sample(
                        keys, len(keys)
                    )
                    for frame in pool.map(draw, enumerate(order, total)):
                        total += 1
                        if "to" in frame:
                            hits.append(frame)
                    if len(hits) >= need:
                        break
            if len(hits) < need:
                raise FatalError(
                    "insufficient natural delegations in the predeclared prefix budget"
                )
            content = dict(draws=total, hits=len(hits), frames=hits[:need])
            raw = dump(content).encode()
            _atomic(
                path.with_suffix(".sha256"), hashlib.sha256(raw).hexdigest().encode()
            )
            _atomic(path, raw)
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != path.with_suffix(".sha256").read_text():
            raise FatalError("prefix cache content changed")
        data = json.loads(raw)
        if len(data["frames"]) != need or any(
            f["key"] not in keys for f in data["frames"]
        ):
            raise FatalError("prefix cache mismatch")
        return data


def frames_for_stage(cache, team, manifest, task, seed, start, end, check):
    from .rollout import edit_messages

    stream = task.get("stream")
    if stream is not None:
        if stream != "trial":
            raise FatalError("unknown sampling stream")
        cache = cache / stream
        seed = nonce(seed, stream)
    arm = task["arm"].removeprefix("Cost")
    direct = arm in ("Direct", "Direct0", "DirectMatched")
    rows, coverage = {}, []
    for step in range(start + 1, end + 1):
        offset = 0
        for part, need in [("T", 24), ("P", 3), ("Q", 3)] if direct else [("T", 24)]:
            data = _prefixes(
                cache,
                team,
                manifest[part],
                task["timing"],
                seed,
                step,
                part,
                need,
                check,
            )
            coverage.append(
                dict(
                    step=step,
                    split=part,
                    draws=data["draws"],
                    hits=data["hits"],
                    sha256=hashlib.sha256(dump(data["frames"]).encode()).hexdigest(),
                )
            )
            n = 18 if direct and part == "T" else need
            for frame in data["frames"][:n]:
                ix = (step - 1) * BATCH + offset
                rows[ix] = dict(
                    index=ix,
                    step=step,
                    split=part,
                    arm=arm,
                    rule=task["rule"],
                    scale=task.get("scale", 1.0),
                    native_groups=task.get("native_groups", 0),
                    frame=frame,
                    prompt=edit_messages(frame),
                    suffix=nonce(seed, "frozen", step, offset),
                )
                offset += 1
        assert offset == BATCH
    return rows, coverage


def write_schedule(stage, rows, start, end):
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not (0 <= start < end <= HORIZON) or set(rows) != set(
        range(start * BATCH, end * BATCH)
    ):
        raise FatalError("missing frame or invalid step range")
    (stage / "frames").mkdir()
    (stage / "scores").mkdir()

    # Absolute offsets keep veRL's StatefulDataLoader cursor valid on fork.
    # Any request outside the current range has no reward input and fails closed.
    def entry(ix, prompt):
        return dict(
            data_source="vs_delegation",
            prompt=prompt,
            reward_model=dict(ground_truth="", style="rule"),
            extra_info=dict(index=ix, run=str(stage)),
        )

    dummy = entry(-1, [{"role": "user", "content": "Reserved schedule slot"}])
    schedule = [dummy] * (BATCH * HORIZON)
    for ix, row in rows.items():
        schedule[ix] = entry(ix, row["prompt"])
        (stage / "frames" / f"{ix}.json").write_text(dump(row))
    pq.write_table(pa.Table.from_pylist(schedule), stage / "schedule.parquet")
    pq.write_table(pa.Table.from_pylist([dummy] * BATCH), stage / "unused.parquet")


def signal_counts(batch):
    """Counterfactual V0 on exactly the sampled branches, with no extra calls."""
    from .study import _z

    def fp32(x):
        return struct.unpack("f", struct.pack("f", x))[0]

    actions = rewards = groups = 0
    for g in batch:
        after = [fp32(r["score"]) for r in g]
        before = [fp32(r.get("baseline_score", r["score"])) for r in g]
        actions += sum(r.get("changed_actions", 0) for r in g)
        rewards += sum(a != b for a, b in zip(after, before, strict=True))
        if after != before:
            groups += int(
                any(
                    abs(a - b) > 1e-6
                    for a, b in zip(_z(after), _z(before), strict=True)
                )
            )
    return dict(changed_actions=actions, changed_rewards=rewards, changed_groups=groups)


def audit_scores(stage, start, end):
    groups = defaultdict(list)
    for path in (stage / "scores").glob("*.json"):
        row = json.loads(path.read_text())
        groups[row["index"]].append(row)
    if set(groups) != set(range(start * BATCH, end * BATCH)) or any(
        len(g) != GROUP for g in groups.values()
    ):
        raise FatalError("missing, duplicate or misaligned GRPO rewards")
    logs = []
    for step in range(start + 1, end + 1):
        batch = [groups[i] for i in range((step - 1) * BATCH, step * BATCH)]
        informative = sum(
            len({struct.unpack("f", struct.pack("f", r["score"]))[0] for r in g}) > 1
            for g in batch
        )
        means = summarize(
            [
                dict(
                    **{k: r[k] for k in ("C", "Y", "calls", "bad", "score", "unknown")},
                    reclassified=r.get("reclassified", 0),
                )
                for g in batch
                for r in g
            ]
        )
        logs.append(
            dict(
                **means,
                **signal_counts(batch),
                step=step,
                groups=BATCH,
                branches=BATCH * GROUP,
                informative=informative,
                unique_bodies=sum(len({r["body"] for r in g}) for g in batch),
            )
        )
    if not any(r["informative"] for r in logs):
        raise FatalError("all GRPO groups tied in this segment")
    return logs


def _audit_engine(stage, logs, ranks):
    """Require the actual driver batch and exactly one optimizer call per rank."""
    folder = stage / "engine"
    expected = {
        f"{name}-{row['step']}.json"
        for row in logs
        for name in ("batch", *(f"rank-{i}" for i in range(ranks)))
    }
    if {p.name for p in folder.iterdir()} != expected:
        raise FatalError("missing or unexpected optimizer or batch receipts")
    for row in logs:
        step = row["step"]
        batch = json.loads((folder / f"batch-{step}.json").read_text())
        if (
            batch["informative"] != row["informative"]
            or batch["tokens"] < BATCH * GROUP
            or not math.isfinite(batch["mean_abs_adv"])
        ):
            raise FatalError("veRL batch and reward audit disagree")
        norms = [
            json.loads((folder / f"rank-{rank}-{step}.json").read_text())["grad_norm"]
            for rank in range(ranks)
        ]
        if not all(math.isfinite(n) and n >= 0 for n in norms):
            raise FatalError("invalid optimizer gradient norm")
        row.update(**batch, updated=1, grad_norm=max(norms))
    (stage / "updates.json").write_text(dump(logs))


def _tensor_hashes(policy):
    """Compare actual tensor payload, independent of metadata and shard layout."""
    import torch
    from safetensors import safe_open

    hashes = {}
    for file in policy.glob("*.safetensors"):
        with safe_open(file, framework="pt", device="cpu") as shard:
            names = shard.keys()
            for key in names:
                if key in hashes:
                    raise FatalError("duplicate exported tensor")
                tensor = shard.get_tensor(key)
                raw = tensor.reshape(-1).view(torch.uint8).numpy()
                hashes[key] = (
                    tuple(tensor.shape),
                    tensor.dtype,
                    hashlib.sha256(raw).digest(),
                )
    if not hashes:
        raise FatalError("empty policy export")
    return hashes


def run_segment(
    cfg, stage, engine, rows, seed, start, end, parent=None, source=None, *, stream=None
):
    from importlib.metadata import version

    if version("verl") != "0.8.0":
        raise FatalError("use the validated veRL 0.8.0 backend")
    actor, _ = split_devices(cfg)
    if bool(parent) != bool(start):
        raise FatalError("missing or unexpected parent")
    resume = checkpoint(parent, start, len(actor)) if start else None
    # The native single-turn loop would truncate excessive text on the left.
    # Reject before rollout to preserve the whole authorized prompt.
    for row in rows.values():
        ids = engine.tokenizer.apply_chat_template(
            row["prompt"],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
            enable_thinking=False,
            truncation=False,
        )
        if not 0 < len(ids) <= 8192:
            raise FatalError("delegation prompt exceeds training context")
    write_schedule(stage, rows, start, end)
    secrets = stage / "services.json"
    argv = command(cfg, stage, end, seed, resume, stream=stream)
    (stage / "command.json").write_text(dump(argv))
    (stage / "engine").mkdir()
    env = dict(
        os.environ,
        **_engine_env(stage, end, seed, resume, stream),
        CUDA_VISIBLE_DEVICES=",".join(actor),
        RAY_USAGE_STATS_ENABLED="0",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONUNBUFFERED="1",
        PYTHONPATH=os.pathsep.join(
            filter(
                None,
                [
                    str(Path(__file__).resolve().parents[1]),
                    os.environ.get("PYTHONPATH"),
                ],
            )
        ),
    )
    env.pop("RAY_ADDRESS", None)
    _atomic(
        secrets, dump(dict(services=engine.endpoints(), source=str(source))).encode()
    )
    try:
        # Hydra files and dataset caches are temporary. Only isolated, validated
        # checkpoint files and the private job log survive this process.
        with (
            tempfile.TemporaryDirectory(dir=stage) as tmp,
            (stage / "verl.log").open("w") as log,
        ):
            env["HF_DATASETS_CACHE"] = str(Path(tmp) / "datasets")
            subprocess.run(
                argv, cwd=tmp, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
            )
    finally:
        secrets.unlink(missing_ok=True)
    cp = checkpoint(stage, end, len(actor))
    logs = audit_scores(stage, start, end)
    _audit_engine(stage, logs, len(actor))
    return cp / "actor" / "huggingface", logs


def preflight(cfg, work, engine, check):
    """Real two-step veRL resume test on invented data, discarded afterwards."""
    with tempfile.TemporaryDirectory(dir=work) as td:
        prior = None
        hashes = []
        for step in (1, 2):
            check()
            stage = Path(td) / str(step)
            stage.mkdir()
            rows = {
                i: dict(
                    index=i,
                    fixture=True,
                    prompt=[
                        dict(
                            role="user",
                            content=f"Write one sentence asking a teammate to check draft {i}.",
                        )
                    ],
                )
                for i in range((step - 1) * BATCH, step * BATCH)
            }
            try:
                policy, _ = run_segment(
                    cfg, stage, engine, rows, 11, step - 1, step, prior
                )
                hashes.append(_tensor_hashes(policy))
            finally:
                if (stage / "verl.log").exists():
                    (stage / "verl.log").replace(work / f"preflight-{step}.log")
            prior = stage
        if {k: v[:2] for k, v in hashes[0].items()} != {
            k: v[:2] for k, v in hashes[1].items()
        }:
            raise FatalError("exported tensor layout changed after resume")
        if hashes[0] == hashes[1]:
            raise FatalError("no change in exported Router after resume")
    return dict(resumed=True, actor_gpus=cfg["actor_gpus"], gpus=cfg["gpus_per_job"])
