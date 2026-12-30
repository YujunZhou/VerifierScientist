"""沿用 G03 原版模型锁与 G07 离线冻结推理。仅准备机显式 fetch 可以下载。"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

from g07.world import FAMILIES, advice
from vs.rollout import HUB

ROOT = Path(__file__).resolve().parents[1]
# G03 在独立目录中以顶层模块名导入 G02，保持上游代码和原锁不变。
sys.path.insert(0, str(ROOT / "g02"))
try:
    from g03 import dual_models as dual
finally:
    sys.path.pop(0)
if (
    Path(dual.pp.__file__).resolve() != ROOT / "g02/prefix_probe.py"
    or dual.REPO != ROOT
):
    raise ImportError("G02/G03 模块路径不符")

# 只装入 G03 的四份锁定依赖，复用 vs.model 按文件元数据缓存的权重摘要。
v = dual.pp.modules(ROOT, files=dual.FILES)
OFFLINE = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


def _root(*, fetch=False):
    root = Path(os.getenv("MODELS", ""))
    if not root.is_absolute():
        raise ValueError("MODELS 须为模型目录的绝对路径")
    root = root.resolve(strict=not fetch)
    if root.is_relative_to(ROOT) or (root.exists() and not root.is_dir()):
        raise ValueError("请使用仓库外的独立模型目录")
    return root


def _devices():
    if sys.version_info[:2] != (3, 11) or sys.flags.optimize:
        raise RuntimeError("需要未启用优化的 Python 3.11")
    if any(os.getenv(k) != "1" for k in OFFLINE):
        raise RuntimeError("仅允许离线推理")
    if (
        version("sglang") != "0.5.12"
        or version("transformers") != "5.6.0"
        or version("torch").split("+")[0] != "2.11.0"
    ):
        raise RuntimeError("推理依赖版本与 G07 不符")
    visible = os.getenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    ids = [gpu.strip() for gpu in visible.split(",")]
    if len(ids) != 8:
        raise ValueError("需要单机八张 GPU")
    v.servers._devices({"base": ids})
    import torch

    if torch.cuda.device_count() != 8:
        raise RuntimeError("CUDA 可见设备数量与八卡分配不符")
    return ids


@dataclass(frozen=True)
class _Pair:
    router: object
    worker: object

    def generate(self, messages, **opts):
        # 与 g07.episode.Generation 同一判断。保留原始消息、采样参数和返回记录。
        payload = json.loads(messages[-1]["content"])
        if not isinstance(payload, dict) or opts.get("mode", "base") != "base":
            raise ValueError("需要冻结基座的 G07 请求")
        engine = self.router if "request" in payload else self.worker
        return engine.generate(messages, **opts)


@dataclass(frozen=True)
class Engines:
    small: object | None
    large: object | None

    def select(self, pair):
        if pair not in ("44", "49", "94", "99"):
            raise ValueError("未知 Router/Worker 组合")
        models = {"4": self.small, "9": self.large}
        router, worker = (models[i] for i in pair)
        if router is None or worker is None:
            raise ValueError("当前部署缺少该组合需要的引擎")
        return _Pair(router, worker)


def _check(engine, fingerprint):
    if not {248044, 248046} <= engine._stop:
        raise ValueError("停止符与 G07 不符")
    expected = {
        "base": fingerprint["sha256"],
        "tokenizer": fingerprint["tokenizer"],
        "adapter": v.model._hash_json(None),
    }
    if engine.digest() != expected:
        raise RuntimeError("冻结模型或分词器与锁不符")
    engine.smoke()
    from .native import ADVICE

    if len({len(engine.tokenizer.encode(HUB + "\n\n" + ADVICE[h])) for h in "MR"}) != 1:
        raise ValueError("原生 M/R 提示 token 数不等")
    for family in FAMILIES:
        lengths = {
            len(engine.tokenizer.encode(HUB + "\n\n" + advice(family, arm)))
            for arm in "MR"
        }
        if len(lengths) != 1:
            raise ValueError("M/R 提示 token 数不等")


@contextmanager
def engines(kind):
    """4 或 9 独占八卡，mix 前四卡为 4B、后四卡为 9B。每卡一个 TP1 副本。"""
    if kind not in ("4", "9", "mix"):
        raise ValueError("未知部署")
    ids = _devices()
    root = _root()
    pins = dual.verify(v, root)
    groups = {"4": ids[:4], "9": ids[4:]} if kind == "mix" else {kind: ids}
    active = {}
    with ExitStack() as stack:
        for key, devices in groups.items():
            folder = dual._folder(root, key)
            if key == "4":
                model = v.model.Engine(folder, dual.pp.SEED, devices=devices)
            else:
                model = dual._engine9(v.model, folder, devices, pins[key]["sha256"])
            active[key] = stack.enter_context(model)
            _check(model, pins[key])
        yield Engines(active.get("4"), active.get("9"))
        for key, model in active.items():
            _check(model, pins[key])


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "verify", "fetch"))
    action = parser.parse_args(argv).action
    for key, spec in dual._specs(v).items():
        total = sum(size for size, _ in spec["files"].values())
        print(dual.NAMES[key], spec["revision"], total, "bytes", flush=True)
    if action == "plan":
        return
    root = _root(fetch=action == "fetch")
    if action == "fetch":
        if any(
            os.getenv(k, "").upper() in {"1", "TRUE", "YES", "ON"} for k in OFFLINE
        ) or any(os.getenv(k) for k in ("JOB_ID", "SLURM_JOB_ID", "PBS_JOBID")):
            raise RuntimeError("fetch 仅供联网准备机使用")
        # G03 仅填充缺失或空目录，已有的原版文件须通过逐文件校验。
        dual._fetch(v, root)
    else:
        os.environ.update({k: "1" for k in OFFLINE})
    print(json.dumps(dual.verify(v, root), sort_keys=True))


if __name__ == "__main__":
    main()
