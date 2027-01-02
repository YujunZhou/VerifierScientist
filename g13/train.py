"""Launch a single isolated veRL process per training cell; preserve a sealed HF export."""

from collections import Counter
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
from .guardian import guarded
from g09.store import check, digest, pack, publish
from g11 import backend
from vs import model, verl_job
from . import plan, serving

ROOT = Path(__file__).resolve().parents[1]


def python_path():
    paths = [
        str(ROOT),
        *(str(Path(x).resolve()) for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x),
    ]
    return os.pathsep.join(dict.fromkeys(paths))


def command(work, stage, path, credit):
    argv = verl_job.command(
        {"model": str(path), "actor_gpus": plan.RANKS}, work, plan.STEPS, plan.SEED
    )
    opts = {k: json.loads(v) for k, v in [x.split("=", 1) for x in argv[3:]]}
    # Use the native stack. The manager replaces only the rollout protocol,
    # expanded per-turn credit and the mapping of one generation to one update.
    opts.update(
        {
            "trainer.default_local_dir": str(stage / "checkpoints"),
            "trainer.experiment_name": "g13_" + credit,
            "trainer.balance_batch": True,
            "data.train_batch_size": plan.BATCH,
            "data.max_prompt_length": 30720,
            "data.max_response_length": 2048,
            "actor_rollout_ref.actor.ppo_mini_batch_size": plan.BATCH,
            "actor_rollout_ref.actor.checkpoint.save_contents": ["hf_model"],
            "actor_rollout_ref.actor.checkpoint.load_contents": [],
            "actor_rollout_ref.rollout.n": plan.GROUP,
            "actor_rollout_ref.rollout.temperature": 0.7,
            "actor_rollout_ref.rollout.max_model_len": 32776,
            "+actor_rollout_ref.rollout.agent.agent_loop_manager_class": "g13.manager.Manager",
            "actor_rollout_ref.rollout.calculate_log_probs": False,
            "+ray_kwargs.ray_init.num_gpus": plan.RANKS,
            "+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH": python_path(),
        }
    )
    # Never call the predecessor's scalar reward path. The rollout manager
    # provides the batch's verified environment scores directly.
    for k in ("reward.custom_reward_function.path", "reward.custom_reward_function.name"):
        del opts[k]
    return argv[:3] + [k + "=" + json.dumps(v) for k, v in opts.items()]


def parquet(work):
    import pyarrow as pa
    import pyarrow.parquet as pq

    # veRL only uses this file for the sequential slot index. Real prompts come
    # from the corresponding live simulator, not from an offline answer file.
    rows = [
        dict(
            data_source="g13",
            prompt=[{"role": "user", "content": "Coordinate the task."}],
            reward_model={"ground_truth": "", "style": "rule"},
            extra_info={"index": i},
        )
        for i in range(plan.STEPS * plan.BATCH)
    ]
    pq.write_table(pa.Table.from_pylist(rows), work / "schedule.parquet")
    pq.write_table(pa.Table.from_pylist(rows[: plan.BATCH]), work / "unused.parquet")


def verify_replicas(engine):
    expected = {f"policy-{r}.json" for r in range(plan.RANKS)}
    check({p.name for p in engine.glob("policy-*.json")} == expected, "missing Router server")
    ports = set()
    for name in expected:
        item = json.loads((engine / name).read_bytes())
        port = item.get("port")
        check(
            item.get("host") == "127.0.0.1"
            and type(port) is int
            and 0 < port <= 65535
            and port not in ports,
            "invalid local Router server",
        )
        ports.add(port)


def audit(engine):
    verify_replicas(engine)
    total = Counter()
    for i in range(1, plan.STEPS + 1):
        item = json.loads((engine / f"batch-{i}.json").read_bytes())
        check(
            item["groups"] == plan.BATCH
            and item["trajectories"] == plan.BATCH * plan.GROUP
            and item["turns"] >= item["trajectories"],
            "training coverage",
        )
        check(
            all(type(v) in (int, float) and math.isfinite(v) for v in item.values()),
            "bad statistics",
        )
        total.update(item)
        norms = [
            json.loads((engine / f"rank-{r}-{i}.json").read_bytes())["grad_norm"]
            for r in range(plan.RANKS)
        ]
        check(all(math.isfinite(n) and n >= 0 for n in norms), "non-finite update")
        total["grad_steps"] += int(max(norms) > 0)
    check(len(list(engine.glob("rank-*.json"))) == plan.STEPS * plan.RANKS, "step count")
    return dict(total)


def export(stage):
    return stage / "checkpoints" / f"global_step_{plan.STEPS}" / "actor" / "huggingface"


def trained(root, job, fp, ids, hints):
    size = job["size"]
    method = job["method"]
    credit = method if method in plan.BASE[1:] else "grpo"
    keys = plan.schedule(job["fold"])
    binding = digest(pack([job, fp, keys, hints, credit, plan.STEPS, plan.SEED]))
    receipt = root / ("train-" + job["id"] + ".json")
    # A completed train followed by an interrupted evaluation is not retrained.
    if receipt.exists():
        prior = json.loads(receipt.read_bytes())
        stage = root / prior["stage"]
        check(
            stage.parent == root
            and prior["binding"] == binding
            and model.model_digest(export(stage)) == prior["model"],
            "export changed",
        )
        check(prior["cost"]["train_seconds"] >= 0, "missing duration")
        return export(stage), dict(prior["cost"], reused_train=1)
    start = time.monotonic()
    stage = Path(tempfile.mkdtemp(dir=root, prefix="train-" + job["id"] + "-"))
    path = backend.folder(size)
    scratch = Path(os.environ.get("G13_SCRATCH", os.environ.get("TMPDIR", "/tmp")))
    check(scratch.is_absolute() and scratch.is_dir(), "missing local scratch")
    with tempfile.TemporaryDirectory(prefix="g13-", dir=scratch) as w:
        work = Path(w).resolve()
        engine = work / "engine"
        engine.mkdir()
        parquet(work)
        with serving.pool(size, fp, ids[plan.RANKS :]) as frozen:
            publish(
                work / "session.json",
                pack(
                    dict(
                        size=size,
                        model=str(path),
                        fp=fp,
                        source=plan.p.setup(),
                        schedule=keys,
                        credit=credit,
                        hints=hints,
                        endpoints=frozen.endpoint,
                    )
                ),
            )
            env = dict(os.environ, **verl_job._engine_env(work, plan.STEPS, plan.SEED, None, None))
            env.pop("RAY_ADDRESS", None)
            env.update(
                CUDA_VISIBLE_DEVICES=",".join(ids[: plan.RANKS]),
                PYTHONPATH=python_path(),
                HF_DATASETS_CACHE=str(work / "datasets"),
            )
            with (stage / "private.log").open("xb") as log:
                with subprocess.Popen(
                    guarded(command(work, stage, path, credit)),
                    cwd=work,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                ) as proc:
                    while True:
                        try:
                            code = proc.wait(timeout=45)
                            break
                        except subprocess.TimeoutExpired:
                            publish(
                                stage / "progress.json",
                                pack(dict(batches=len(list(engine.glob("batch-*.json"))))),
                            )
            check(code == 0, "private veRL failure")
        stats = audit(engine)
        check(
            stats["grad_steps"] > 0 or stats["nonzero_turns"] == 0,
            "all gradients zero despite signal",
        )
        publish(
            stage / "steps.json",
            pack(
                [
                    json.loads((engine / f"batch-{i}.json").read_bytes())
                    for i in range(1, plan.STEPS + 1)
                ]
            ),
        )
    sha = model.model_digest(export(stage))
    stats["train_seconds"] = round(time.monotonic() - start, 3)
    publish(receipt, pack(dict(binding=binding, model=sha, stage=stage.name, cost=stats)))
    return export(stage), stats
