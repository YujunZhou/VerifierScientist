"""Synthetic only. No cluster, model, labels, holdout or GPU execution."""

import json
import tempfile
import unittest
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

from vs import verl_job
from vs.dispatch import FatalError
from . import teach as t, teach_reward as rw


def payload(n=27):
    def example(i, train):
        row = dict(
            src="S",
            family=f"example-{train}-{i // 2}",
            case=f"key-{train}-{i}",
            text=f"Public request {train}-{i // 2}",
            d=0.5,
            r=i % 2,
        )
        if train:
            row.update(static="D", five="R", open="?")
        return row

    return dict(
        size="4",
        fold=0,
        train=[example(i, True) for i in range(n)],
        test=[example(i, False) for i in range(3)],
    )


def pinned():
    try:
        return version("verl") == "0.8.0"
    except PackageNotFoundError:
        return False


class Teach(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name)

    def test_boundary(self):
        src = payload()
        t.validate(src)
        for group, field, value in [
            ("test", "family", src["train"][0]["family"]),
            ("test", "static", "D"),
            ("train", "src", "external"),
            ("train", "d", True),
            ("train", "r", float("nan")),
            ("train", "d", 1.1),
            ("train", "case", src["test"][1]["case"]),
            ("train", "text", " "),
            ("train", "text", src["test"][1]["text"]),
            ("train", "open", 1),
            ("train", "label", "secret"),
        ]:
            bad = deepcopy(src)
            bad[group][0][field] = value
            with self.assertRaises(ValueError, msg=field):
                t.validate(bad)
        for other in [dict(size="3"), dict(fold=4), dict(train=[]), dict(test=[])]:
            with self.assertRaises(ValueError):
                t.validate({**src, **other})

    def test_schedule_and_weights(self):
        data = payload()
        sequences = []
        for arm in t.ARMS:
            records = t.frames(data["train"], arm)
            self.assertEqual(sorted(records), list(range(48)))
            self.assertEqual(len({r["frame"]["case"] for r in records.values()}), 27)
            sequences.append([v["prompt"] for v in records.values()])
            self.assertFalse(
                any(
                    "False" in str(p) or "example-" in str(p) or "key-" in str(p)
                    for p in sequences[-1]
                )
            )
            self.assertEqual(
                set(r["frame"]["teacher"] for r in records.values()),
                {"direct": {"?"}, "static": {"D"}, "five": {"R"}, "open": {"?"}}[arm],
            )
        self.assertTrue(all(x == sequences[0] for x in sequences))
        self.assertEqual(rw.value("D", 0.2, 0.8, "?"), 0.2)
        self.assertEqual(rw.value("R", 0.2, 0.8, "?"), 0.8)
        self.assertEqual(rw.value("R", 0, 0, "R"), 0.25)
        self.assertEqual(rw.value("D", 0, 0, "R"), 0)
        self.assertEqual(rw.value("DR", 1, 1, "D"), -1.0)

    def test_reward_receipts(self):
        import pyarrow.parquet as pq

        records = t.frames(payload(20)["train"], "static")
        verl_job.write_schedule(self.work, records, 0, 1)
        rows = pq.read_table(self.work / "schedule.parquet").to_pylist()
        self.assertEqual(len(rows), 48)
        self.assertTrue(all(x["reward_model"]["ground_truth"] == "" for x in rows))
        for r, frame in zip(rows[:24], records.values(), strict=True):
            for action in ("D", "R", " D ", "R", "?", "D", "R", "D"):
                score = rw.compute_score(r["data_source"], action, "", r["extra_info"])
                self.assertEqual(
                    score,
                    rw.value(
                        action.strip(), frame["frame"]["d"], frame["frame"]["r"], "D"
                    ),
                )
        log = t.audit(self.work, records)
        self.assertEqual(log[0]["informative"], 24)
        self.assertEqual(log[0]["dr_sampled"], 24)
        self.assertEqual(log[0]["dr_informative"], 24)
        with self.assertRaises(ValueError):
            rw.compute_score("bad", "D", "", rows[0]["extra_info"])
        (self.work / "frames/0.json").write_text("{}")
        with self.assertRaises(ValueError):
            rw.compute_score("vs_delegation", "D", "", rows[0]["extra_info"])
        next((self.work / "scores").glob("*.json")).unlink()
        with self.assertRaises(FatalError):
            t.audit(self.work, records)

    def test_no_teacher_eval(self):
        data = payload()["test"]
        for row in data:
            row.update(d=1.0, r=0.0)
        choices = ["R", "R", "D"]
        actual = t.summary(data, ["D"] * 3, choices)["S"]
        self.assertEqual(actual["requests"], 3)
        self.assertEqual(actual["families"], 2)
        self.assertEqual(actual["base"], 1.0)
        self.assertEqual(actual["trained"], 0.5)
        self.assertEqual(actual["change"], 0.5)
        self.assertEqual(actual["minus_base"], -0.5)
        self.assertEqual(actual["minus_D"], -0.5)
        self.assertEqual(actual["minus_R"], 0.5)
        self.assertEqual(t.classify([[1.0, 34, "D"], [1.0, 49, "R"]], [34, 49]), "D")
        self.assertEqual(t.classify([[0.0, 34, "D"], [1.0, 49, "R"]], [34, 49]), "R")
        with self.assertRaises(ValueError):
            t.classify([[1.0, 34, "D"]], [34, 49])
        with self.assertRaises(ValueError):
            t.summary(data, ["D"] * 3, ["R", "D", "D"])

    def test_four_folds_and_seals(self):
        data = payload()
        cases = {
            r["case"]: {k: r[k] for k in ("case", "src", "family")}
            for r in data["test"] + data["train"]
        }
        for fold in range(4):
            data["fold"] = fold
            train, test = data["train"], data["test"]
            assignment = {
                r["case"]: "S" + str((fold + int(r in train)) % 4) for r in train + test
            }
            with patch.dict(
                "sys.modules",
                {"g11.protocol": SimpleNamespace(CASES=cases, FOLD=assignment)},
            ):
                f = self.work / f"teach-{fold}.json"
                raw = json.dumps(data).encode()
                f.write_bytes(raw)
                seal = sha256(raw).hexdigest()
                (self.work / "teach.sha256").write_text(f"{seal}  {f.name}\n")
                self.assertEqual(t.load_export(f), (data, seal))
                assignment[train[0]["case"]] = "S" + str(fold)
                with self.assertRaises(ValueError):
                    t.load_export(f)
                f.write_bytes(raw + b" ")
                with self.assertRaisesRegex(ValueError, "seal"):
                    t.load_export(f)

    def test_sparse_groups(self):
        import pyarrow.parquet as pq

        rows = payload(24)["train"]
        for r in rows:
            r.update(d=0.0, r=0.0, static="R")
        records = t.frames(rows, "static")
        verl_job.write_schedule(self.work, records, 0, 1)
        inputs = pq.read_table(self.work / "schedule.parquet").to_pylist()
        for i, r in enumerate(inputs[:24]):
            for choice in ["R", "D"] * 4 if i % 2 else ["D"] * 8:
                rw.compute_score(r["data_source"], choice, "", r["extra_info"])
        logs = t.audit(self.work, records)
        logs[0].update(grad_norm=1.0, tokens=192)
        stats = t._stats(records, logs)
        self.assertEqual(stats["signal"], 0)
        self.assertEqual(stats["dr_observed"], 0)
        self.assertEqual(stats["dr_informative"], 12)
        self.assertEqual(stats["changed_groups"], 12)
        self.assertEqual(stats["teacher_tiebreak"], 12)

    def test_deployed_compare_and_report(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                self.messages = messages
                return [1, 2, 3]

            def encode(self, c, add_special_tokens):
                return [ord(c)]

        class FakeServer:
            def __init__(self, *args, **kwargs):
                self.calls = 0

            def generate(self, role, args):
                self.calls += 1
                assert args["token_ids_logprob"] == [68, 82]
                assert args["input_ids"] == [1, 2, 3]
                p = int(role == "base")
                return dict(
                    output_ids=[42],
                    meta_info=dict(
                        finish_reason=dict(type="length"),
                        prompt_tokens=3,
                        output_token_ids_logprobs=[[[p, 68, "D"], [1 - p, 82, "R"]]],
                    ),
                )

            def close(self):
                assert self.calls == 4

        with (
            patch("vs.servers.Servers", FakeServer),
            patch("vs.model.model_digest", return_value="trained"),
        ):
            scores, _ = t._evaluate(
                "m",
                "cp",
                Tokenizer(),
                dict(base="original", vocab=100),
                list(range(8)),
                ["request", "request", "other"],
            )
        self.assertEqual(scores, [["D"] * 3, ["R"] * 3])
        rows = payload()["test"]
        table = {s: t.summary(rows, *scores)["S"] for s in t.SOURCES}
        t._publish(self.work, payload(), {"open": ({"steps": 1}, table)})
        out = (self.work / "LATEST.txt").read_text()
        body, seal = out.rsplit("END_TEACH ", 1)
        self.assertEqual(sha256(body.encode()).hexdigest(), seal.strip())
        self.assertNotIn("Public request", out)
        self.assertEqual(out.count("SOURCE "), len(t.SOURCES))

    def test_local_scratch(self):
        import tarfile

        local = self.work / "scratch"
        durable = self.work / "stage"
        local.mkdir()
        durable.mkdir()
        args = dict(
            x.split("=", 1)
            for x in t.command(local, Path("/m"), "9", 49, durable=durable)[3:]
        )
        self.assertEqual(
            json.loads(args["trainer.default_local_dir"]), str(durable / "checkpoints")
        )
        self.assertEqual(
            json.loads(args["data.train_files"]), str(local / "schedule.parquet")
        )
        self.assertEqual(
            json.loads(args["+ray_kwargs.ray_init.runtime_env.env_vars.VS_ENGINE_DIR"]),
            str(local / "engine"),
        )
        for name in ("frames", "scores", "engine"):
            (local / name).mkdir()
            (local / name / "0.json").write_text("{}")
        (local / "updates.json").write_text("[]")
        t._pack(local, durable)
        self.assertTrue((durable / "updates.json").exists())
        self.assertFalse((durable / "frames").exists())
        with tarfile.open(durable / "private.tar.gz") as receipt:
            self.assertIn("scores/0.json", receipt.getnames())

    @unittest.skipUnless(pinned(), "requires veRL 0.8")
    def test_four_tokens_and_reward_range(self):
        import asyncio
        import numpy as np
        import torch
        from verl.experimental.agent_loop.agent_loop import (
            AgentLoopMetrics,
            AgentLoopOutput,
            AgentLoopWorker,
        )
        from verl.trainer.ppo.ray_trainer import compute_advantage

        class Pad:
            pad_token_id = 0

            def pad(self, data, *, max_length, **kwargs):
                ids = data["input_ids"]
                blanks = [0] * (max_length - len(ids))

                def padded(vals):
                    return torch.tensor(
                        [
                            blanks + vals
                            if self.padding_side == "left"
                            else vals + blanks
                        ]
                    )

                return dict(
                    input_ids=padded(ids), attention_mask=padded([1] * len(ids))
                )

        worker = object.__new__(AgentLoopWorker)
        worker.tokenizer = Pad()
        worker.processor = None
        worker.distillation_enabled = False
        worker.reward_loop_worker_handles = None
        worker.mm_processor_kwargs = {}
        worker.rollout_config = SimpleNamespace(prompt_length=8, response_length=4)
        rewards = [-1.0, 0.0, 0.25, 1.25] * 2

        async def build():
            values = []
            for i, reward in enumerate(rewards):
                length = 1 + i % 4
                out = AgentLoopOutput(
                    prompt_ids=[9, 8, 7],
                    response_ids=[4] * length,
                    response_mask=[1] * length,
                    reward_score=reward,
                    metrics=AgentLoopMetrics(),
                    extra_fields={},
                )
                values.append(
                    await worker._agent_loop_postprocess(
                        out, validate=False, raw_prompt=[]
                    )
                )
            return worker._postprocess(
                values, input_non_tensor_batch={"uid": np.zeros(8, dtype=int)}
            )

        inputs = asyncio.run(build())
        batch = inputs.batch
        mask = batch["response_mask"]
        self.assertEqual(mask.sum(dim=1).tolist(), [1, 2, 3, 4] * 2)
        self.assertEqual(batch["rm_scores"].sum(dim=1).tolist(), rewards)
        self.assertEqual(
            batch["rm_scores"][torch.arange(8), mask.sum(dim=1) - 1].tolist(), rewards
        )
        batch["token_level_rewards"] = batch["rm_scores"].clone()
        result = compute_advantage(
            inputs, adv_estimator="grpo", num_repeat=8, norm_adv_by_std_in_grpo=True
        )
        r = torch.tensor(rewards)
        torch.testing.assert_close(
            result.batch["advantages"],
            mask * ((r - r.mean()) / (r.std() + 1e-6))[:, None],
        )

    def test_configs(self):
        for size in ("4", "9"):
            argv = t.command(self.work, Path("/offline/model"), size, 49)
            args = {k: json.loads(v) for k, v in [s.split("=", 1) for s in argv[3:]]}
            self.assertEqual(argv[1:3], ["-m", "verl.trainer.main_ppo"])
            self.assertEqual(args["actor_rollout_ref.actor.strategy"], "fsdp2")
            self.assertEqual(args["actor_rollout_ref.rollout.name"], "sglang")
            self.assertEqual(args["algorithm.adv_estimator"], "grpo")
            self.assertEqual(args["trainer.n_gpus_per_node"], 8)
            self.assertEqual(args["trainer.total_training_steps"], 49)
            self.assertEqual(args["data.train_batch_size"], 24)
            self.assertEqual(args["actor_rollout_ref.rollout.n"], 8)
            self.assertEqual(args["actor_rollout_ref.model.path"], "/offline/model")
            self.assertEqual(
                args["reward.custom_reward_function.path"],
                str(Path(rw.__file__).resolve()),
            )

    @unittest.skipUnless(pinned(), "full check requires pinned veRL environment")
    def test_verl08_hydra_cpu(self):
        import hydra
        import ray
        from verl.utils.config import validate_config
        from verl.trainer.ppo.reward import get_custom_reward_fn
        from verl.experimental.reward_loop.reward_loop import migrate_legacy_reward_impl

        self.assertFalse(ray.is_initialized())
        with hydra.initialize_config_module("verl.trainer.config", version_base=None):
            for size in ("4", "9"):
                cmd = t.command(self.work, Path("/offline/model"), size, 49)
                cfg = hydra.compose("ppo_trainer", overrides=cmd[3:])
                cfg = migrate_legacy_reward_impl(cfg)
                validate_config(cfg, use_reference_policy=True, use_critic=False)
                self.assertTrue(get_custom_reward_fn(cfg))
        self.assertFalse(ray.is_initialized())


if __name__ == "__main__":
    unittest.main()
