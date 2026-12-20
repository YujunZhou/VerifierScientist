"""离线推理客户端。基座和已合并的评测策略各用独立、只读的 SGLang 副本。"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import threading

from .servers import CONTEXT, Servers


MESSAGE = 256


def _hash_json(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _directory(path):
    root = Path(path).expanduser().resolve(strict=True)
    if not root.is_dir() or (root / "adapter_config.json").exists():
        raise ValueError("需要本地原版或已合并的 HF 模型目录")
    if not (root / "config.json").is_file() or not any(root.glob("*.safetensors")):
        raise ValueError("缺少 config.json 或 safetensors 权重")
    return root


@lru_cache(maxsize=128)
def _file_digest(file, identity):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_digest(path) -> str:
    """对模型配置、分片索引和权重按文件名求摘要，同一进程内复用未改变的文件。"""
    root = _directory(path)
    files = [root / "config.json", *root.glob("*.safetensors")]
    for name in ("generation_config.json", "model.safetensors.index.json"):
        if (root / name).is_file():
            files.append(root / name)
    hashes = {}
    for file in files:
        s = file.stat()
        identity = (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
        hashes[file.name] = _file_digest(file, identity)
    return _hash_json(hashes)


def _parameter_count(root):
    from safetensors import safe_open

    total = 0
    for file in root.glob("*.safetensors"):
        with safe_open(file, framework="numpy") as shard:
            for name in shard.keys():
                total += math.prod(shard.get_slice(name).get_shape())
    return total


def _inspect(root):
    config = json.loads((root / "config.json").read_text())
    family = config.get("model_type")
    text = config.get("text_config", config)
    if family not in ("qwen3_5", "qwen3") or any(
        c.get("quantization_config") is not None for c in (config, text)
    ):
        raise ValueError("需要未量化的 Qwen3.5-4B 或 Qwen3-8B")
    # 完整 Qwen3.5 的分片还包含视觉权重。
    low, high = (3.5, 4.8) if family == "qwen3_5" else (7.5, 8.8)
    if not low < _parameter_count(root) / 1e9 < high:
        raise ValueError("模型规模不符")
    eos = text.get("eos_token_id", config.get("eos_token_id"))
    generation = root / "generation_config.json"
    if generation.exists():
        eos = json.loads(generation.read_text()).get("eos_token_id", eos)
    stops = set(eos if isinstance(eos, list) else [eos])
    stops.discard(None)
    return family, text["vocab_size"], stops


def _tokenizer(root):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    )


def _logprob(value):
    if not isinstance(value, (float, int)) or not math.isfinite(value):
        raise FloatingPointError("无效的 SGLang 对数概率")
    return value


class Engine:
    """调用方可并发发出请求。只有创建副本的 Engine 拥有进程。"""

    def __init__(
        self, path, seed=11, *, devices, policy_path=None, policy_devices=None
    ):
        groups = {"base": devices}
        if policy_path is not None:
            groups["policy"] = policy_devices
        elif policy_devices:
            raise ValueError("缺少已合并的策略目录")
        self._init(path, seed, policy_path, groups=groups)

    @classmethod
    def attach(cls, endpoints):
        """奖励进程仅连接已有服务，既不分配 GPU，也不再次读取全量权重。"""
        if (
            set(endpoints) != {"path", "policy_path", "seed", "digest", "servers"}
            or not isinstance(endpoints["servers"], dict)
            or not isinstance(endpoints["digest"], dict)
        ):
            raise ValueError("必须提供由主进程生成的本地服务配置")
        engine = cls.__new__(cls)
        engine._init(**endpoints)
        return engine

    def _init(self, path, seed, policy_path, *, groups=None, digest=None, servers=None):
        self.seed = seed
        self._lock = threading.Lock()
        self.poll = lambda: None
        base = _directory(path)
        self._paths = {"base": str(base)}
        self._family, self._vocab, self._stop = _inspect(base)
        self.tokenizer = _tokenizer(base)
        self._stop.add(self.tokenizer.eos_token_id)
        self._stop.discard(None)
        if not self._stop or not self.tokenizer.chat_template:
            raise ValueError("缺少结束符或聊天模板")
        if policy_path is not None:
            policy = _directory(policy_path)
            if self._family != "qwen3_5" or _inspect(policy)[:2] != (
                self._family,
                self._vocab,
            ):
                raise ValueError("评测策略与基座模型不兼容")
            self._paths["policy"] = str(policy)

        self._initial = self.digest() if digest is None else dict(digest)
        if (
            digest is not None
            and self._initial["tokenizer"] != self._tokenizer_digest()
        ):
            raise RuntimeError("附着时分词器摘要不符")
        self._servers = Servers(
            self._paths,
            {"base": self._initial["base"], "policy": self._initial["adapter"]},
            seed=seed,
            groups=groups,
            endpoints=servers,
        )

    def _tokenizer_digest(self):
        with self._lock:
            return _hash_json(
                [
                    self.tokenizer.backend_tokenizer.to_str(),
                    self.tokenizer.chat_template,
                    self.tokenizer.special_tokens_map,
                    sorted(self._stop),
                ]
            )

    def digest(self):
        return {
            "base": model_digest(self._paths["base"]),
            "tokenizer": self._tokenizer_digest(),
            "adapter": model_digest(self._paths["policy"])
            if "policy" in self._paths
            else _hash_json(None),
        }

    def endpoints(self):
        """仅供同一台机器上的训练子进程使用，含临时访问凭据。"""
        return dict(
            path=self._paths["base"],
            policy_path=self._paths.get("policy"),
            seed=self.seed,
            digest=self._initial.copy(),
            servers=self._servers.endpoints(),
        )

    def _prompt(self, messages):
        with self._lock:
            ids = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=False,
                enable_thinking=False,
                truncation=False,
            )
        if not 0 < len(ids) < CONTEXT:
            raise ValueError(f"无可用上下文，最长 {CONTEXT} token")
        return ids

    def _request(self, role, prompt, temperature, budget, seed, labels=None):
        if type(seed) is not int or not 0 <= seed < 1 << 63:
            raise ValueError("请求种子须为非负 int64")
        # 0.5.12 的 sampling_seed 仅在 --enable-deterministic-inference 下有效。
        # 显式指定整个词表，避免混入贪心请求时切换有序/无序的抽样路径。
        params = dict(
            temperature=temperature,
            max_new_tokens=budget,
            sampling_seed=seed,
            top_k=self._vocab,
            top_p=1.0,
            min_p=0.0,
            repetition_penalty=1.0,
            stop_token_ids=sorted(self._stop),
            no_stop_trim=True,
        )
        payload = dict(
            input_ids=prompt,
            sampling_params=params,
            return_logprob=True,
            logprob_start_len=len(prompt),
            stream=False,
        )
        if labels is not None:
            payload["token_ids_logprob"] = labels
        self.poll()
        response = self._servers.generate(role, payload)
        self.poll()
        meta = response["meta_info"]
        ids = response["output_ids"]
        if (
            meta.get("prompt_tokens") != len(prompt)
            or not 0 < len(ids) <= budget
            or any(type(i) is not int or not 0 <= i < self._vocab for i in ids)
            or meta["finish_reason"]["type"] not in {"stop", "length"}
        ):
            raise RuntimeError("SGLang 生成失败或上下文不一致")
        return ids, meta

    def classify_action(self, messages):
        """只在四个固定的单 token 候选间取冻结基座的最高分。"""
        prompt = self._prompt(messages)
        codes = "HLA?"
        with self._lock:
            encoded = [
                self.tokenizer.encode(c, add_special_tokens=False) for c in codes
            ]
        if any(len(token) != 1 for token in encoded):
            raise ValueError("判定符号必须各为一个 token")
        tokens = [token[0] for token in encoded]
        if len(set(tokens)) != len(codes):
            raise ValueError("判定符号对应的 token 不唯一")
        _, meta = self._request("base", prompt, 0.0, 1, self.seed, tokens)
        rows = meta["output_token_ids_logprobs"][0]
        scores = {token: _logprob(score) for score, token, _ in rows}
        if len(rows) != len(tokens) or set(scores) != set(tokens):
            raise RuntimeError("判定候选分数缺失或重复")
        return codes[max(range(len(tokens)), key=lambda i: scores[tokens[i]])]

    def generate(
        self, messages, *, seed, mode="base", temperature=0.7, max_new_tokens=MESSAGE
    ):
        if mode not in {"base", "policy"} or (
            mode == "policy" and self._family == "qwen3"
        ):
            raise ValueError("无效角色或备用 Worker 请求了策略")
        if not math.isfinite(temperature) or temperature < 0 or 0 < temperature < 1e-6:
            raise ValueError("温度无效")
        if type(max_new_tokens) is not int or not 0 < max_new_tokens <= (
            MESSAGE if mode == "policy" else 2048
        ):
            raise ValueError("生成长度超过角色上限")
        # 零步改写和冻结回合共用基座。评测更新后的策略时绝不切换基座的权重。
        role = mode if mode in self._paths else "base"
        prompt = self._prompt(messages)
        budget = min(max_new_tokens, CONTEXT - len(prompt))
        ids, meta = self._request(role, prompt, temperature, budget, seed)
        pairs = meta["output_token_logprobs"]
        if [token for _, token, _ in pairs] != ids:
            raise RuntimeError("逐 token 对数概率与输出不匹配")
        scores = [_logprob(value) for value, _, _ in pairs]
        # SGLang 先检查长度，再检查 EOS，两者同时发生时按 EOS 计。
        if ids[-1] in self._stop:
            reason = "eos"
        elif meta["finish_reason"]["type"] == "length" and len(ids) == budget:
            reason = "context" if budget < max_new_tokens else "length"
        else:
            raise RuntimeError("生成意外提前结束")
        with self._lock:
            text = self.tokenizer.decode(
                ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
        result = dict(
            text=text,
            mode=mode,
            temperature=temperature,
            seed=seed,
            prompt_ids=prompt,
            generated_ids=ids,
            behavior_logprobs=scores if temperature else [0.0] * len(ids),
            finish_reason=reason,
            policy_version=self._initial["adapter"] if mode == "policy" else None,
        )
        result["record_sha256"] = _hash_json(result)
        return result

    def smoke(self):
        digest = self.digest()
        if digest != self._initial:
            raise RuntimeError("冻结权重或分词器发生变化")
        prompt = [{"role": "user", "content": "请只回复 OK"}]
        opts = dict(seed=11, max_new_tokens=3)
        # 每次调用已校验分数有限。跨卡只比较原始 token，允许对数概率舍入差异。
        before = self.generate(prompt, **opts, temperature=0.0)["generated_ids"]
        if self._family == "qwen3_5":
            sample = self.generate(prompt, mode="policy", **opts)["generated_ids"]
            if sample != self.generate(prompt, mode="policy", **opts)["generated_ids"]:
                raise RuntimeError("本机重复请求的采样结果不一致")
        if before != self.generate(prompt, **opts, temperature=0.0)["generated_ids"]:
            raise RuntimeError("冻结基座输出发生变化")
        return dict(ok=True, digest=digest, trainable=0)

    def close(self):
        self._servers.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
