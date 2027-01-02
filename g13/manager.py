"""G13 extension for the pinned veRL 0.8.0 driver. The learner sees Router outputs only."""

import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time
from uuid import uuid4

import numpy as np
import torch
from verl import DataProto
from g09.store import check, pack, publish
from . import plan, episodes, serving


def objects(values):
    a = np.empty(len(values), dtype=object)
    a[:] = values
    return a


def flatten(rolls):
    return [turn for r in rolls for turn in r["turns"]]


def tensors(turns, pad, width=None):
    """Keep each original prompt intact. Alignment rows have no loss tokens."""
    real = len(turns)
    check(real > 0, "empty batch")
    padded = turns + [turns[0]] * ((-real) % plan.RANKS)
    n = len(padded)
    p = max(len(t["prompt"]) for t in padded)
    a = width or max(len(t["action"]) for t in padded)
    ids = torch.full((n, p + a), pad, dtype=torch.long)
    attention = torch.zeros_like(ids)
    rm = torch.zeros((n, a), dtype=torch.float32)
    for i, t in enumerate(padded):
        x, y = t["prompt"], t["action"]
        check(0 < len(x) and 0 < len(y) <= a and len(x) + len(y) <= 32768, "token budget")
        ids[i, p - len(x) : p + len(y)] = torch.tensor(x + y)
        attention[i, p - len(x) : p + len(y)] = 1
        if i < real:
            rm[i, len(y) - 1] = t["target"]
    mask = attention[:, p:].clone()
    mask[real:] = 0
    arrays = dict(
        input_ids=ids,
        attention_mask=attention,
        position_ids=(attention.cumsum(1) - 1).clamp(min=0),
        prompts=ids[:, :p].contiguous(),
        responses=ids[:, p:].contiguous(),
        response_mask=mask,
        rm_scores=rm,
    )
    return DataProto.from_dict(
        tensors=arrays,
        non_tensors={
            "uid": objects([t["group"] for t in padded]),
            "multi_modal_inputs": objects([{} for _ in padded]),
        },
        meta_info={"temperature": 0.7, "global_token_num": attention.sum(-1).tolist()},
    )


def evidence_prompt(tokenizer, messages, future, full, budget):
    # K=1 variant. Keep the student's action ids, re-encode its prompt only.
    def make(observation):
        m = [dict(x) for x in messages]
        m[-1]["content"] += (
            "\n\nFuture evidence:\nAfter current action:\nObservation: " + observation
        )
        return tokenizer.apply_chat_template(
            m,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
            enable_thinking=False,
            truncation=False,
        )

    clean = future.replace("<", "＜").replace(">", "＞")
    return make(clean if full else "not provided")[-budget:]


class Manager:
    """One driver per training run. Delegate generation to veRL's own SGLang pool."""

    @classmethod
    def create(cls, config, llm_client, **kwargs):
        from verl.trainer.ppo import ray_trainer as rt

        root = Path(os.environ["VS_ENGINE_DIR"])
        from .train import verify_replicas

        verify_replicas(root)
        info = json.loads((root.parent / "session.json").read_bytes())
        # Ray's driver is a different process. Prime native sources once before
        # the first concurrent generation and bind them to the validated panel.
        check(plan.p.setup() == info["source"], "changed panel in trainer")
        self = cls(info, llm_client, serving.attached(info), root)
        check(
            config.trainer.balance_batch and config.actor_rollout_ref.rollout.n == plan.GROUP,
            "unexpected training contract",
        )
        self.install(rt)
        return self

    def __init__(self, info, llm, worker, root):
        self.info, self.llm, self.worker, self.root = info, llm, worker, root
        self.pad = self.worker.tokenizer.pad_token_id
        check(self.pad is not None, "missing pad")
        self.steps = 0
        self.rolls = None

    def install(self, rt):
        # Preserve fit(), FSDP2, serving, weight sync, PPO loss and checkpoints.
        # This is the first point after the one-row-per-sample union in veRL 0.8.
        driver = rt.RayPPOTrainer
        check(not getattr(driver, "_g13", False), "duplicate driver")
        driver._g13 = True
        original = driver._update_actor

        def balance(trainer, batch, metrics, **kw):
            self.expand(trainer, batch)

        def update(trainer, batch):
            from omegaconf import open_dict

            actor = trainer.config.actor_rollout_ref.actor
            old = actor.ppo_mini_batch_size
            check(len(batch) % plan.GROUP == 0, "expanded PPO group")
            # Exactly one optimizer step, even when conversations differ in length.
            with open_dict(actor):
                actor.ppo_mini_batch_size = len(batch) // plan.GROUP
                try:
                    return original(trainer, batch)
                finally:
                    actor.ppo_mini_batch_size = old

        driver._balance_batch = balance
        driver._update_actor = update
        rt.compute_advantage = self.compute

    def episode(self, loop, idx, draw):
        slot = idx // plan.GROUP
        key = self.info["schedule"][slot]
        case = plan.p.CASES[key]
        note = self.info["hints"].get(case["src"], "")
        cost = Counter()
        saved = []

        def count(r):
            cost.update(
                calls=1,
                prompt=len(r["prompt_ids"]),
                generated=len(r["generated_ids"]),
                cut=int(r["finish_reason"] != "eos"),
            )
            return r

        def router(messages, *, seed, mode="base", temperature=0.7, max_new_tokens=2048):
            check(mode == "base" and temperature == 0.7, "sampling policy")
            try:
                x = self.worker._prompt(messages)
            except ValueError as exc:
                if str(exc) == "无可用上下文，最长 32768 token":
                    cost.update(overflow=1, cut=1)
                raise
            limit = min(max_new_tokens, 32768 - len(x))
            params = dict(
                temperature=temperature,
                top_p=1.0,
                top_k=-1,
                min_p=0.0,
                repetition_penalty=1.0,
                max_new_tokens=limit,
                sampling_seed=seed,
                stop_token_ids=[248044, 248046],
                no_stop_trim=True,
                logprobs=False,
            )
            task = self.llm.generate(request_id=uuid4().hex, prompt_ids=x, sampling_params=params)
            output = asyncio.run_coroutine_threadsafe(task, loop).result()
            y = list(output.token_ids)
            check(
                0 < len(y) <= limit and output.stop_reason in ("stop", "length"),
                "actor stopped unexpectedly",
            )
            eos = y[-1] in self.worker._stop
            check(eos or (len(y) == limit and output.stop_reason == "length"), "actor EOS")
            with self.worker._lock:
                text = self.worker.tokenizer.decode(
                    y, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
            saved.append(dict(prompt=x, action=y, messages=[dict(m) for m in messages]))
            return count(
                dict(
                    prompt_ids=x,
                    generated_ids=y,
                    text=text,
                    finish_reason="eos"
                    if eos
                    else ("context" if limit < max_new_tokens else "length"),
                )
            )

        def worker(messages, **opts):
            return count(self.worker.generate(messages, **opts))

        stream = 10000 + slot * plan.GROUP + draw
        row = episodes.run(case, self.info["size"], stream, note, router, worker)
        if cost["overflow"] and len(row["turns"]) == len(saved) + 1:
            check(row["outcome"]["bad"] and not row["turns"][-1]["valid"], "overflow status")
            row["turns"].pop()
        check(len(saved) == len(row["turns"]) and saved, "Router/action misalignment")
        ok = int(row["outcome"]["ok"])
        for turn, action in zip(row["turns"], saved, strict=True):
            turn.update(action, group=str(slot), target=ok)
        return dict(
            src=case["src"],
            uid=str(slot),
            score=ok,
            turns=row["turns"],
            initial=row["initial"],
            cost=dict(cost),
        )

    async def collect(self, first):
        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=16) as pool:
            tasks = [
                loop.run_in_executor(pool, self.episode, loop, i, i % plan.GROUP)
                for i in range(first * plan.GROUP, (first + plan.BATCH) * plan.GROUP)
            ]
            # All calls settle before shutdown, including if any sibling raises.
            rows = await asyncio.gather(*tasks, return_exceptions=True)
        for row in rows:
            if isinstance(row, BaseException):
                raise row
        return rows

    def generate_sequences(self, prompts):
        start = time.monotonic()
        self.steps += 1
        first = (self.steps - 1) * plan.BATCH
        expected = np.repeat(np.arange(first, first + plan.BATCH), plan.GROUP)
        check(
            self.rolls is None
            and prompts.meta_info["global_steps"] == self.steps
            and np.array_equal(
                [r["index"] for r in prompts.non_tensor_batch["extra_info"]], expected
            ),
            "unexpected generation slots",
        )
        # Keep the Ray driver's own loop intact when running asynchronous RPCs.
        with ThreadPoolExecutor(max_workers=1) as thread:
            self.rolls = thread.submit(asyncio.run, self.collect(first)).result()
        return DataProto.from_dict(
            tensors={
                "g13_slot": torch.tensor(expected),
                "response_mask": torch.zeros(len(expected), 1, dtype=torch.long),
            },
            meta_info={"timing": {"team_rollout": time.monotonic() - start}},
        )

    def expand(self, trainer, batch):
        n = plan.GROUP * plan.BATCH
        check(
            len(batch) == n == len(self.rolls)
            and [int(r["uid"]) for r in self.rolls] == batch.batch["g13_slot"].tolist(),
            "trajectory expansion",
        )
        original = batch.non_tensor_batch["uid"]
        check(
            len(set(original)) == plan.BATCH
            and all(len(set(original[i : i + plan.GROUP])) == 1 for i in range(0, n, plan.GROUP)),
            "uid collision",
        )
        self.trainer = trainer
        expanded = tensors(flatten(self.rolls), self.pad)
        batch.batch = expanded.batch
        batch.non_tensor_batch = expanded.non_tensor_batch
        batch.meta_info = expanded.meta_info

    def views(self, indices, width):
        turns = flatten(self.rolls)
        result = []
        for full in (True, False):
            selected = []
            for i in indices:
                t = turns[i]
                check(bool(t["future"]), "OCSD missing observation")
                x = evidence_prompt(
                    self.worker.tokenizer,
                    t["messages"],
                    t["future"],
                    full,
                    32768 - len(t["action"]),
                )
                selected.append(dict(t, prompt=x))
            batch = tensors(selected, self.pad, width)
            scores, _ = self.trainer._compute_old_log_prob(batch)
            result.append(scores.batch["old_log_probs"][: len(indices)].clone())
        return tuple(result)

    def compute(self, batch, adv_estimator, **kwargs):
        from .credit import advantages

        check(
            adv_estimator == "grpo" and self.rolls and kwargs["num_repeat"] == plan.GROUP,
            "estimator dispatch",
        )
        n = len(flatten(self.rolls))
        mask = batch.batch["response_mask"]
        check(not mask[n:].any() and mask[:n].any(-1).all(), "invalid actor masks")
        a, stats = advantages(
            self.info["credit"],
            self.rolls,
            mask[:n],
            batch.batch["old_log_probs"][:n],
            lambda indices: self.views(indices, mask.shape[-1]),
        )
        check(
            a.shape == mask[:n].shape and torch.isfinite(a).all() and not a[~mask[:n].bool()].any(),
            "nonfinite/unmasked estimator",
        )
        adv = torch.zeros_like(mask, dtype=torch.float32)
        adv[:n] = a
        batch.batch["advantages"] = adv
        batch.batch["returns"] = adv.clone()
        counts = Counter()
        for r in self.rolls:
            counts.update(r["cost"])
        counts["successes"] = sum(r["score"] for r in self.rolls)
        stats.update(counts)
        publish(self.root / f"batch-{self.steps}.json", pack(stats))
        self.rolls = None
        return batch
