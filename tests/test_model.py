"""Synthetic, small random Qwen3.5. No model files, GPUs or task data needed."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
)

from vs.model import Engine


MESSAGES = [{"role": "user", "content": "hello world"}]


def tiny_model():
    text = dict(
        vocab_size=80,
        hidden_size=32,
        intermediate_size=48,
        head_dim=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=2,
        layer_types=["full_attention", "linear_attention"],
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        eos_token_id=0,
    )
    vision = dict(
        depth=1,
        hidden_size=32,
        intermediate_size=48,
        num_heads=2,
        out_hidden_size=32,
        num_position_embeddings=16,
    )
    config = Qwen3_5Config(text_config=text, vision_config=vision)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(5)
        model = Qwen3_5ForConditionalGeneration(config)
    vocab = {"end": 0, "unk": 1, "hello": 2, "world": 3, "reply": 4}
    vocab.update({f"t{i}": i for i in range(5, 80)})
    for i, c in enumerate("HLA?", 5):
        del vocab[f"t{i}"]
        vocab[c] = i
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="unk"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, eos_token="end", unk_token="unk"
    )
    tok.chat_template = (
        "{% if enable_thinking is not false %}{{ raise_exception('thinking') }}{% endif %}"
        "{{ messages[-1].content }}{% if add_generation_prompt %} reply{% endif %}"
    )
    return model, tok


def engine(seed=11):
    with patch("vs.model._load", return_value=tiny_model()):
        return Engine(".", device="cpu", seed=seed)


def message(e, seed=5, limit=5):
    return e.generate(
        MESSAGES, mode="policy", temperature=1.0, seed=seed, max_new_tokens=limit
    )


class ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

    def setUp(self):
        self.e = engine()

    def test_constrained_judge(self):
        self.assertIn(self.e.classify_action(MESSAGES), "HLA?")
        self.assertEqual(
            self.e.classify_action(MESSAGES), self.e.classify_action(MESSAGES)
        )

    def test_production_guard(self):
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            Engine(".", device="cpu")
        with self.assertRaises((FileNotFoundError, ValueError)):
            Engine("https://invalid.example/model")

    def test_alternate_worker(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from vs.model import AlternateWorker

        model = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=80,
                hidden_size=32,
                intermediate_size=48,
                head_dim=16,
                num_attention_heads=2,
                num_key_value_heads=1,
                num_hidden_layers=1,
                eos_token_id=0,
            )
        )
        with patch("vs.model._load", return_value=(model, self.e.tokenizer)):
            worker = AlternateWorker(".", device="cpu")
        self.assertFalse(any(p.requires_grad for p in worker.base.parameters()))
        self.assertFalse(hasattr(worker, "policy"))
        self.assertTrue(worker.smoke()["ok"])
        self.assertNotIn("adapter", worker.digest())
        sample = worker.generate(MESSAGES, seed=11, max_new_tokens=4)
        self.assertEqual(sample["mode"], "base")
        self.assertEqual(sample["prompt_ids"], [2, 3, 4])
        with self.assertRaises(ValueError):
            worker.generate(MESSAGES, seed=11, mode="policy")

    def test_reset_is_fresh_model_without_reload(self):
        e = self.e
        base = e.base
        e.update([(message(e), 0.5)])
        e.reset(23)
        self.assertIs(e.base, base)
        fresh = engine(23)
        self.assertEqual(e.digest(), fresh.digest())
        self.assertEqual(message(e), message(fresh))
        self.assertEqual(
            e.update([(message(e), 0.5)]), fresh.update([(message(fresh), 0.5)])
        )
        self.assertEqual(e.digest(), fresh.digest())

    def test_zero_advantage_at_initial_policy_is_noop(self):
        e = self.e
        state = e.digest()
        result = e.update([(message(e), 0.0)])
        self.assertFalse(result["updated"])
        self.assertFalse(e.optimizer.state)
        self.assertEqual(state, e.digest())

    def test_digest_detects_configuration_and_template_drift(self):
        e = self.e
        before = e.digest()
        e.base.config._name_or_path = "moved/to/another/node"
        self.assertEqual(before, e.digest())
        e.base.config.text_config.rope_parameters["rope_theta"] = 12345.0
        self.assertNotEqual(before["base"], e.digest()["base"])
        e.tokenizer.chat_template += " unexpected"
        self.assertNotEqual(before["tokenizer"], e.digest()["tokenizer"])
        with self.assertRaises(RuntimeError):
            e.smoke()
        with tempfile.TemporaryDirectory() as d, self.assertRaises(RuntimeError):
            e.save(Path(d) / "invalid.pt")

    def test_logits_must_be_finite_even_when_greedy(self):
        with torch.no_grad():
            self.e.base.lm_head.weight[1].fill_(float("nan"))
        with self.assertRaises(FloatingPointError):
            self.e.generate(MESSAGES, seed=3, temperature=0, max_new_tokens=2)

    def test_eos_is_included_once_and_context_cannot_overflow(self):
        first = message(self.e)["generated_ids"][0]
        model, tok = tiny_model()
        model.generation_config.eos_token_id = [0, first]
        with patch("vs.model._load", return_value=(model, tok)):
            e = Engine(".", device="cpu")
        g = message(e)
        self.assertEqual(g["finish_reason"], "eos")
        self.assertEqual(g["generated_ids"], [first])
        self.assertEqual(e.update([(g, 1.0)])["tokens"], 1)
        with patch("vs.model.CONTEXT", 4):
            short = message(self.e)
        self.assertEqual(short["finish_reason"], "context")
        self.assertEqual(len(short["generated_ids"]), 1)

    def test_step_clips_accumulated_gradient(self):
        e = self.e
        norms = []

        def record_norm(optimizer, args, kwargs):
            grads = [p.grad.norm() for p in e.adapters.values()]
            norms.append(torch.stack(grads).norm().item())

        e.optimizer.register_step_pre_hook(record_norm)
        sample = message(e)
        result = e.update([(sample, 1.0e5), (message(e, seed=10), -1.0e5)])
        self.assertEqual(result["slots"], 2)
        self.assertGreater(result["grad_norm"], 1.0)
        self.assertEqual(len(norms), 1)
        self.assertAlmostEqual(norms[0], 1.0, places=5)

    def test_template_mode_seed_and_exact_logprob(self):
        e = self.e
        state = torch.random.get_rng_state()
        a = message(e)
        self.assertEqual(a["prompt_ids"], [2, 3, 4])
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        message(e, seed=40)
        self.assertEqual(json.loads(json.dumps(a)), message(e))
        ids = a["generated_ids"]
        self.assertTrue(0 < len(ids) <= 5)
        self.assertEqual(len(ids), len(a["behavior_logprobs"]))
        # Independent teacher-forced check. No truncation or top-k renormalization.
        pred = (
            e.base(input_ids=torch.tensor([[2, 3, 4] + ids[:-1]]), use_cache=False)
            .logits[0, 2:]
            .log_softmax(-1)
        )
        got = pred[torch.arange(len(ids)), ids]
        torch.testing.assert_close(
            torch.tensor(a["behavior_logprobs"]), got, atol=1e-4, rtol=1e-4
        )
        greedy = e.generate(MESSAGES, seed=12, temperature=0, max_new_tokens=2)
        self.assertEqual(greedy["generated_ids"][0], pred[0].argmax().item())

    def test_adapter_location_and_parameter_freeze(self):
        e = self.e
        self.assertFalse(any(p.requires_grad for p in e.base.parameters()))
        names = [n for n, p in e.policy.named_parameters() if p.requires_grad]
        self.assertEqual(len(names), 8)
        for n in names:
            self.assertRegex(n, r"language_model.layers.0.self_attn.[qkvo]_proj.[AB]$")
        self.assertEqual(e.digest(), engine().digest())
        self.assertNotEqual(e.digest()["adapter"], engine(23).digest()["adapter"])
        self.assertTrue(e.smoke()["ok"])

    def test_single_step_fixed_denominator_and_base_isolation(self):
        e = self.e
        base_before = e.generate(MESSAGES, seed=5, max_new_tokens=5)
        hashes = e.digest()
        sample = message(e)
        result = e.update([(sample, 0.3)])
        self.assertTrue(result["updated"])
        self.assertEqual(result["step"], 1)
        self.assertEqual(result["slots"], 1)
        self.assertEqual(result["tokens"], len(sample["generated_ids"]))
        self.assertGreater(result["grad_norm"], 0)
        self.assertAlmostEqual(result["kl"], 0, places=7)
        expected = -0.3 * sum(sample["behavior_logprobs"]) / (16 * 256)
        self.assertAlmostEqual(result["loss"], expected, places=7)
        self.assertNotEqual(hashes["adapter"], e.digest()["adapter"])
        self.assertEqual(hashes["base"], e.digest()["base"])
        self.assertEqual(e.generate(MESSAGES, seed=5, max_new_tokens=5), base_before)
        self.assertTrue(all(p.grad is None for p in e.base.parameters()))
        self.assertTrue(e.smoke()["ok"])

    def test_exact_forward_kl(self):
        e = self.e
        for name, p in e.policy.named_parameters():
            if name.endswith(".B"):
                with torch.no_grad():
                    p.fill_(0.3)
        sample = message(e)
        ids = sample["generated_ids"]
        inputs = torch.tensor([sample["prompt_ids"] + ids[:-1]])

        def logp(model):
            return (
                model(input_ids=inputs, use_cache=False)
                .logits[0, -len(ids) :]
                .log_softmax(-1)
            )

        with torch.no_grad():
            p, q = logp(e.policy), logp(e.base)
            kl = (p.exp() * (p - q)).sum().item() / (16 * 256)
            expected = -p[torch.arange(len(ids)), ids].sum().item() / (16 * 256)
        self.assertGreater(kl, 0)
        result = e.update([(sample, 1.0)])
        self.assertAlmostEqual(result["kl"], kl, places=9)
        self.assertAlmostEqual(result["loss"], expected + 0.001 * kl, places=8)

    def test_empty_stale_invalid_and_foreign(self):
        e = self.e
        a = message(e)
        e.update([(a, 1.0)])
        before = e.digest()
        self.assertFalse(e.update([])["updated"])
        new = message(e)
        forged = copy.deepcopy(new)
        forged["generated_ids"][0] = 0
        forged["behavior_logprobs"][0] = 1.0
        for g in [
            a,
            e.generate(MESSAGES, seed=1, max_new_tokens=1),
            e.generate(MESSAGES, seed=1, mode="policy", max_new_tokens=1),
            forged,
            message(engine(23)),
        ]:
            with self.assertRaises(ValueError):
                e.update([(g, 1.0)])
        with self.assertRaises(ValueError):
            e.update([(new, float("nan"))])
        with self.assertRaises(ValueError):
            e.update([(new, 1.0)] * 17)
        self.assertEqual(e.digest(), before)
        self.assertEqual(e.update([(new, 1.0)])["step"], 2)

    def test_limits(self):
        for kwargs in (
            {"mode": "worker"},
            {"temperature": -1},
            {"mode": "policy", "max_new_tokens": 257},
            {"max_new_tokens": 2049},
        ):
            with self.assertRaises(ValueError):
                self.e.generate(MESSAGES, seed=3, **kwargs)
        with self.assertRaisesRegex(ValueError, "32768"):
            self.e.generate([{"role": "user", "content": "hello " * 32768}], seed=2)

    def test_snapshot_continuation_including_rng_and_adam(self):
        e = self.e
        e.update([(message(e), 1.0)])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "state.pt"
            before = e.digest()
            e.save(path)
            rng = torch.rand(6)
            nxt = message(e, seed=8)
            expected = e.update([(nxt, -0.2)])
            other = engine(23)
            other.load(path)
            self.assertEqual(other.digest(), before)
            torch.testing.assert_close(torch.rand(6), rng, atol=0, rtol=0)
            self.assertEqual(message(other, seed=8), nxt)
            self.assertEqual(other.update([(nxt, -0.2)]), expected)
            self.assertEqual(other.digest(), e.digest())
            with torch.no_grad():
                next(other.base.parameters()).add_(1)
            with self.assertRaises(ValueError):
                other.load(path)
