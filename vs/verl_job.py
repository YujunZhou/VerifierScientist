"""One local veRL 0.8 job. All training, GRPO and checkpoint IO belong to veRL."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile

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
        or not all(devices)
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


def command(cfg, stage, end, seed, resume=None):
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
    opts["+actor_rollout_ref.rollout.engine_kwargs.sglang.random_seed"] = nonce(
        seed, "stage", end
    ) % (2**30)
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
            _atomic(path, dump(content).encode())
        data = json.loads(path.read_text())
        if len(data["frames"]) != need or any(
            f["key"] not in keys for f in data["frames"]
        ):
            raise FatalError("prefix cache mismatch")
        return data


def frames_for_stage(cache, team, manifest, task, seed, start, end, check):
    from .rollout import edit_messages

    arm = task["arm"].removeprefix("Cost")
    direct = arm in ("Direct", "Direct0")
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
        informative = sum(len({r["score"] for r in g}) > 1 for g in batch)
        means = summarize(
            [
                {k: r[k] for k in ("C", "Y", "calls", "bad", "score", "unknown")}
                for g in batch
                for r in g
            ]
        )
        logs.append(
            dict(
                **means,
                step=step,
                groups=BATCH,
                branches=BATCH * GROUP,
                informative=informative,
                unique_bodies=sum(len({r["body"] for r in g}) for g in batch),
            )
        )
    if not any(r["informative"] for r in logs):
        raise FatalError("all GRPO groups tied in this segment")
    (stage / "updates.json").write_text(dump(logs))
    return logs


def run_segment(cfg, stage, engine, rows, seed, start, end, parent=None, source=None):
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
    argv = command(cfg, stage, end, seed, resume)
    (stage / "command.json").write_text(dump(argv))
    env = dict(
        os.environ,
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
    return cp / "actor" / "huggingface", logs


def preflight(cfg, work, engine, check):
    """Real two-step veRL resume test on invented data, discarded afterwards."""
    from .model import model_digest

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
                hashes.append(model_digest(policy))
            finally:
                if (stage / "verl.log").exists():
                    (stage / "verl.log").replace(work / f"preflight-{step}.log")
            prior = stage
        if hashes[0] == hashes[1]:
            raise FatalError("no change in exported Router after resume")
    return dict(resumed=True, actor_gpus=cfg["actor_gpus"], gpus=cfg["gpus_per_job"])
