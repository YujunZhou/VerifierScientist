"""离线 Qwen3.5 引擎。每个实验进程独占一个 Engine，所有调用串行。"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

import torch
from torch import nn
from torch.nn import functional as F


CONTEXT = 32768
MESSAGE = 256
SLOTS = 16
KL = 0.001
RANK = 16
ALPHA = 32


def _load(path: str, device: torch.device, *, alternate: bool):
    root = Path(path).expanduser()
    if not root.is_dir():
        raise FileNotFoundError("必须提供本地模型目录")
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("推理和训练必须使用支持 BF16 的 CUDA 设备")
    with torch.cuda.device(device):
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("CUDA 设备必须支持原生 BF16")
    if (root / "adapter_config.json").exists():
        raise ValueError("必须从无适配器的基础模型开始")
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    family = "qwen3" if alternate else "qwen3_5"
    if config.get("model_type") != family or "quantization_config" in config:
        raise ValueError(f"需要未量化的 {family} 原版配置")

    from transformers import (
        AutoTokenizer,
        Qwen3ForCausalLM,
        Qwen3_5ForConditionalGeneration,
    )

    loader = Qwen3ForCausalLM if alternate else Qwen3_5ForConditionalGeneration
    tokenizer = AutoTokenizer.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    )
    with torch.cuda.device(device):
        model, info = loader.from_pretrained(
            root,
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            output_loading_info=True,
        )
    if any(
        info.get(k)
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(f"基础模型权重不完整或不匹配 {info}")
    low, high = (7.5, 8.8) if alternate else (3.5, 4.6)
    if not low < model.num_parameters() / 1e9 < high:
        raise ValueError("模型规模不符合指定版本")
    return model.to(device), tokenizer


class _LoRA(nn.Module):
    """仅策略树持有此模块。主权重用原精度，优化器和低秩旁路用 FP32。"""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.linear = linear
        device = linear.weight.device
        self.A = nn.Parameter(
            torch.empty(RANK, linear.in_features, device=device, dtype=torch.float32)
        )
        self.B = nn.Parameter(
            torch.empty(linear.out_features, RANK, device=device, dtype=torch.float32)
        )

    def forward(self, x):
        delta = F.linear(F.linear(x.float(), self.A), self.B)
        return self.linear(x) + (delta * (ALPHA / RANK)).to(x.dtype)


def _hash_json(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _hash_tensors(named):
    digest = hashlib.sha256()
    for name, tensor in named.items():
        digest.update(str((name, tuple(tensor.shape), tensor.dtype)).encode())
        # 逐块传到 CPU，避免复制整个词嵌入表或全部权重。
        raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
        for block in raw.split(64 * 1024 * 1024):
            digest.update(memoryview(block.cpu().numpy()))
    return digest.hexdigest()


class _Generator:
    def __init__(self, path, device, *, alternate):
        self.device = torch.device(device)
        self.base, self.tokenizer = _load(path, self.device, alternate=alternate)
        self.base.requires_grad_(False).eval()
        eos = self.base.generation_config.eos_token_id
        self.stop = set(eos if isinstance(eos, list) else [eos])
        self.stop.add(self.tokenizer.eos_token_id)
        self.stop.discard(None)
        if not self.stop or not self.tokenizer.chat_template:
            raise ValueError("缺少结束符或对话模板")
        self._initial = self._base_digest()

    def _base_digest(self) -> dict[str, str]:
        """重新核对实际内存中的权重、模板和分词器。大模型上仅在检查点调用。"""
        config = self.base.config.to_dict()
        for section in (
            config,
            config.get("text_config", {}),
            config.get("vision_config", {}),
        ):
            section.pop("_name_or_path", None)
        return {
            "base": _hash_json([config, _hash_tensors(self.base.state_dict())]),
            "tokenizer": _hash_json(
                [
                    self.tokenizer.backend_tokenizer.to_str(),
                    self.tokenizer.chat_template,
                    self.tokenizer.special_tokens_map,
                    sorted(self.stop),
                ]
            ),
        }

    def _source(self, mode):
        if mode != "base":
            raise ValueError("冻结 Worker 不接受策略模式")
        return self.base, None

    def _check_frozen(self, current):
        if (
            any(p.requires_grad or p.grad is not None for p in self.base.parameters())
            or any(current[k] != self._initial[k] for k in ("base", "tokenizer"))
            or any(isinstance(m, _LoRA) for m in self.base.modules())
        ):
            raise RuntimeError("冻结模型或分词器发生变化")

    @torch.no_grad()
    def classify_action(self, messages):
        """Constrain a single answer to one of the four public action labels."""
        ids = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
            enable_thinking=False,
            truncation=False,
        )
        if not 0 < len(ids) < CONTEXT:
            raise ValueError("invalid verifier context length")
        codes = "HLA?"
        tokens = [self.tokenizer.encode(c, add_special_tokens=False) for c in codes]
        if any(len(t) != 1 for t in tokens) or len({t[0] for t in tokens}) != len(
            codes
        ):
            raise ValueError("verifier requires distinct single-token labels")
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        y = self.base(input_ids=x, use_cache=False, logits_to_keep=1).logits[
            0, -1, [t[0] for t in tokens]
        ]
        if not torch.isfinite(y).all():
            raise FloatingPointError("invalid verifier logits")
        return codes[int(y.argmax())]

    @torch.no_grad()
    def generate(
        self,
        messages: list[dict],
        *,
        seed: int,
        mode: str = "base",
        temperature: float = 0.7,
        max_new_tokens: int = MESSAGE,
    ) -> dict:
        """仅 policy 用于生成交接正文，普通 Router、Worker、判定和提案均为 base。"""
        if (
            mode not in {"base", "policy"}
            or not math.isfinite(temperature)
            or temperature < 0
        ):
            raise ValueError("未知模式或温度无效")
        if not 0 < max_new_tokens <= (MESSAGE if mode == "policy" else 2048):
            raise ValueError("生成长度超过角色上限")
        prompt = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
            enable_thinking=False,
            truncation=False,
        )
        if not 0 < len(prompt) < CONTEXT:
            raise ValueError("无可用上下文，最长 32768 token")
        budget = min(max_new_tokens, CONTEXT - len(prompt))
        reason = "context" if budget < max_new_tokens else "length"
        model, version = self._source(mode)
        rng = torch.Generator(device=self.device).manual_seed(seed)
        current = torch.tensor([prompt], dtype=torch.long, device=self.device)
        cache = None
        ids, scores = [], []
        # 不继承 generation_config 中的 top-k / top-p / 重复惩罚等处理器。
        for i in range(budget):
            if i % 64 == 0 and getattr(self, "poll", None):
                self.poll()
            out = model(
                input_ids=current,
                use_cache=True,
                past_key_values=cache,
                logits_to_keep=1,
            )
            cache = out.past_key_values
            if cache is None:
                raise RuntimeError("生成缓存不可用")
            logits = out.logits[:, -1].float()
            if temperature == 0:
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("贪心生成遇到非有限值")
                current = logits.argmax(dim=-1, keepdim=True)
            else:
                logp = (logits / temperature).log_softmax(-1)
                current = torch.multinomial(logp.exp(), 1, generator=rng)
                scores.append(logp.gather(-1, current))
            token = current.item()
            ids.append(token)
            if token in self.stop:
                reason = "eos"
                break
        result = dict(
            text=self.tokenizer.decode(
                ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            ),
            mode=mode,
            temperature=temperature,
            seed=seed,
            prompt_ids=prompt,
            generated_ids=ids,
            behavior_logprobs=torch.cat(scores).flatten().tolist()
            if scores
            else [0.0] * len(ids),
            finish_reason=reason,
            policy_version=version,
        )
        result["record_sha256"] = _hash_json(result)
        return result


class AlternateWorker(_Generator):
    """仅用于执行系统迁移检查的独立、只读 Qwen3-8B。"""

    def __init__(self, path: str, device: str = "cuda:0"):
        super().__init__(path, device, alternate=True)

    def digest(self) -> dict[str, str]:
        return self._base_digest()

    def smoke(self) -> dict:
        current = self.digest()
        self._check_frozen(current)
        self.generate(
            [{"role": "user", "content": "请只回复 OK"}],
            seed=11,
            temperature=0.0,
            max_new_tokens=3,
        )
        return dict(ok=True, digest=current, trainable=0)


class Engine(_Generator):
    def __init__(self, path: str, seed: int = 11, device: str = "cuda:0"):
        super().__init__(path, device, alternate=False)
        if self.base.config.text_config.attention_dropout != 0:
            raise ValueError("要求零 dropout")
        # 保持不同的模块树和缓存，不在 Worker 路径上安装或切换钩子。
        self.policy = copy.deepcopy(
            self.base, {id(p): p for p in self.base.parameters()}
        )
        for layer in self.policy.model.language_model.layers:
            if layer.layer_type != "full_attention":
                continue
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                proj = getattr(layer.self_attn, name)
                setattr(layer.self_attn, name, _LoRA(proj))
        self.policy.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        self.policy.eval()
        self.adapters = {
            k: p for k, p in self.policy.named_parameters() if p.requires_grad
        }
        if not self.adapters:
            raise ValueError("未找到全注意力投影层")
        self.reset(seed)

    def reset(self, seed: int):
        """新的独立实验从同一冻结权重开始，不继承梯度、适配器或动量。"""
        self.seed, self.step = seed, 0
        rng = torch.Generator(device=self.device).manual_seed(seed)
        self.policy.eval()
        self.policy.zero_grad(set_to_none=True)
        for module in self.policy.modules():
            if isinstance(module, _LoRA):
                nn.init.kaiming_uniform_(module.A, a=math.sqrt(5), generator=rng)
                nn.init.zeros_(module.B)
        self.optimizer = torch.optim.AdamW(
            self.adapters.values(),
            lr=1e-5,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.0,
        )

    def digest(self) -> dict[str, str]:
        return {**self._base_digest(), "adapter": _hash_tensors(self.adapters)}

    def _source(self, mode):
        if mode == "policy":
            return self.policy, self._version()
        return super()._source(mode)

    def _version(self):
        return _hash_json(
            [
                self._initial["base"],
                self._initial["tokenizer"],
                _hash_tensors(self.adapters),
                self.step,
            ]
        )

    def _loss(self, record, advantage):
        # 单条无 padding 的因果前移。最后 N 个预测依次对应 N 个原始采样 id。
        ids = record["generated_ids"]
        inputs = torch.tensor([record["prompt_ids"] + ids[:-1]], device=self.device)
        labels = torch.tensor(ids, device=self.device)
        kwargs = dict(input_ids=inputs, use_cache=False, logits_to_keep=len(ids))
        with torch.no_grad():
            ref = self.base(**kwargs).logits[0].float().log_softmax(-1)
        logp = self.policy(**kwargs).logits[0].float().log_softmax(-1)
        selected = logp.gather(-1, labels[:, None]).sum()
        # ∑ p ∇log p = ∇∑p = 0。去掉该零项，避免同策略 KL 因浮点误差产生假更新。
        kl = (logp.exp() * (logp - ref).detach()).sum() / (SLOTS * MESSAGE)
        return -advantage * selected / (SLOTS * MESSAGE) + KL * kl, kl

    def update(self, samples: list[tuple[dict, float]]) -> dict:
        """一次同策略全批更新。缺失的计划槽位用零贡献，分母恒为 16 × 256。"""
        if len(samples) > SLOTS:
            raise ValueError("每步至多 16 条消息")
        version = self._version()
        tokens = 0
        for g, advantage in samples:
            if (
                g.get("mode") != "policy"
                or g.get("temperature") != 1.0
                or g.get("policy_version") != version
                or not math.isfinite(advantage)
                or g.get("record_sha256")
                != _hash_json({k: v for k, v in g.items() if k != "record_sha256"})
            ):
                raise ValueError("样本非当前训练策略、记录已变更或优势非有限值")
            tokens += len(g["generated_ids"])
        stats = dict(
            updated=False,
            loss=0.0,
            kl=0.0,
            grad_norm=0.0,
            tokens=tokens,
            slots=len(samples),
            step=self.step,
        )
        if not samples:
            return stats
        self.optimizer.zero_grad(set_to_none=True)
        self.policy.train()
        try:
            for g, advantage in samples:
                loss, kl = self._loss(g, advantage)
                loss.backward()
                stats["loss"] += loss.item()
                stats["kl"] += kl.item()
            norm = nn.utils.clip_grad_norm_(
                self.adapters.values(), 1.0, error_if_nonfinite=True
            )
            stats["grad_norm"] = norm.item()
            if stats["grad_norm"] > 0:
                self.optimizer.step()
                self.step += 1
                stats.update(updated=True, step=self.step)
        finally:
            self.policy.eval()
            self.optimizer.zero_grad(set_to_none=True)
        return stats

    def smoke(self) -> dict:
        current = self.digest()
        self._check_frozen(current)
        prompt = [{"role": "user", "content": "请只回复 OK"}]
        before = self.generate(prompt, seed=11, temperature=0.0, max_new_tokens=3)
        policy = self.generate(
            prompt, seed=11, temperature=0.0, mode="policy", max_new_tokens=3
        )
        after = self.generate(prompt, seed=11, temperature=0.0, max_new_tokens=3)
        if before != after or (
            self.step == 0 and policy["generated_ids"] != before["generated_ids"]
        ):
            raise RuntimeError("基础模型隔离或初始化检查失败")
        return dict(
            ok=True,
            step=self.step,
            digest=current,
            trainable=sum(p.numel() for p in self.adapters.values()),
        )

    def save(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        current = self.digest()
        self._check_frozen(current)
        state = dict(
            schema=1,
            digest=current,
            step=self.step,
            seed=self.seed,
            adapter={name: p.detach() for name, p in self.adapters.items()},
            optimizer=self.optimizer.state_dict(),
            rng=torch.random.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(self.device)
            if self.device.type == "cuda"
            else None,
            python_rng=random.getstate(),
        )
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            torch.save(state, tmp_path)
            os.replace(tmp_path, path)
        finally:
            tmp_path.unlink(missing_ok=True)

    def load(self, path: Path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        actual = self.digest()
        if (
            state["schema"] != 1
            or list(state["adapter"]) != list(self.adapters)
            or any(actual[k] != state["digest"][k] for k in ("base", "tokenizer"))
            or _hash_tensors(state["adapter"]) != state["digest"]["adapter"]
            or (state["cuda_rng"] is None) != (self.device.type == "cpu")
        ):
            raise ValueError("快照版本、基础模型、分词器、适配器或设备不匹配")
        with torch.no_grad():
            for name, p in self.adapters.items():
                p.copy_(state["adapter"][name])
        self.optimizer.load_state_dict(state["optimizer"])
        self.step, self.seed = state["step"], state["seed"]
        torch.random.set_rng_state(state["rng"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], self.device)
        random.setstate(state["python_rng"])
