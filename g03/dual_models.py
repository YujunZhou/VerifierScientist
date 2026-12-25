"""G03 模型准备与冻结推理。只有准备机的 fetch 可下载锁定的原版模型。"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
import threading

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if __name__ == "__main__":
    sys.path.insert(0, str(REPO / "g02"))

import prefix_probe as pp  # noqa: E402 - locate the pinned G02 interface in a standalone checkout

FILES = ("vs/servers.py", "vs/model.py", "scripts/models.py", "scripts/models.lock.json")
NAMES = {"4": "Qwen/Qwen3.5-4B", "9": "Qwen/Qwen3.5-9B"}
LOCK_SHA256 = "00e0d42870fb68772e1e5d8b6dbde33f95f9424067f94c0446ad4dd400770729"


def _specs(v):
    raw = (HERE / "qwen9.lock").read_bytes()
    if hashlib.sha256(raw).hexdigest() != LOCK_SHA256 or v.models.PRIMARY != NAMES["4"]:
        raise ValueError("模型清单不符")
    return {"4": v.spec, "9": json.loads(raw)[NAMES["9"]]}


def _folder(root, key):
    folder = root.expanduser().resolve() / NAMES[key].split("/")[1]
    if folder.is_symlink() or folder.is_relative_to(REPO):
        raise ValueError("模型须放在仓库外的独立目录，不能链接模型目录")
    return folder


def _check_files(v, folder, files):
    # 与 v3 下载器核验相同的文件集合与 Git blob，分片与引擎共用按 stat 缓存的摘要。
    if not folder.is_dir():
        raise ValueError(f"缺少模型目录 {folder.name}")
    for file in folder.iterdir():
        if file.is_symlink() or (
            file.name not in files and not (file.name == ".cache" and file.is_dir())
        ):
            raise ValueError("模型目录包含链接或额外文件")
    for name, (size, expected) in files.items():
        file = folder / name
        if not file.is_file() or file.is_symlink() or file.stat().st_size != size:
            raise ValueError(f"模型文件缺失或大小不符 {name}")
        if expected.startswith("git:"):
            h = hashlib.sha1(f"blob {size}\0".encode())
            h.update(file.read_bytes())
            actual = "git:" + h.hexdigest()
        else:
            s = file.stat()
            identity = (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
            actual = v.model._file_digest(file, identity)
        if actual != expected:
            raise ValueError(f"模型文件摘要不符 {name}")


def _inspect9(model, folder):
    config = json.loads((folder / "config.json").read_text())
    text = config.get("text_config") if isinstance(config, dict) else None
    if (
        not isinstance(text, dict)
        or config.get("model_type") != "qwen3_5"
        or type(text.get("vocab_size")) is not int
        or text["vocab_size"] <= 0
        or any(c.get("quantization_config") is not None for c in (config, text))
        or model._parameter_count(folder) != 9_653_104_368
    ):
        raise ValueError("仅接受锁定的未量化 Qwen3.5-9B")
    eos = text.get("eos_token_id", config.get("eos_token_id"))
    stops = set(eos if isinstance(eos, list) else [eos])
    stops.discard(None)
    return "qwen3_5", text["vocab_size"], stops


def verify(v, root: Path) -> dict:
    result = {}
    for key, spec in _specs(v).items():
        folder = _folder(root, key)
        _check_files(v, folder, spec["files"])
        folder = v.model._directory(folder)
        if key == "4":
            family, vocab, stops = v.model._inspect(folder)
            if family != "qwen3_5":
                raise ValueError("不是 Qwen3.5-4B")
        else:
            _, vocab, stops = _inspect9(v.model, folder)
        # Validate the actual templates and stop IDs before reserving the GPUs.
        tok = v.model._tokenizer(folder)
        stops.add(tok.eos_token_id)
        stops.discard(None)
        if not stops or not tok.chat_template:
            raise ValueError("分词器缺少模板或结束符")
        token_digest = v.model._hash_json(
            [tok.backend_tokenizer.to_str(), tok.chat_template, tok.special_tokens_map, sorted(stops)]
        )
        result[key] = dict(
            revision=spec["revision"],
            sha256=v.model.model_digest(folder),
            vocab=vocab,
            tokenizer=token_digest,
        )
    if any(result["4"][k] != result["9"][k] for k in ("vocab", "tokenizer")):
        raise ValueError("两模型分词器或词表不符")
    return result


def _fetch(v, root):
    for key, spec in _specs(v).items():
        folder = _folder(root, key)
        if folder.exists() and any(folder.iterdir()):
            _check_files(v, folder, spec["files"])
        else:
            v.models.stage(NAMES[key], spec, folder, fetch=True)


def _engine9(model, folder, devices, expected):
    # 只扩展本批的冻结构造入口。生成、摘要、TP1 服务、请求验证和关闭均沿用原版。
    class Engine9(model.Engine):
        def __init__(self):
            self.seed = pp.SEED
            self._lock = threading.Lock()
            self.poll = lambda: None
            base = model._directory(folder)
            self._paths = {"base": str(base)}
            self._family, self._vocab, self._stop = _inspect9(model, base)
            self.tokenizer = model._tokenizer(base)
            self._stop.add(self.tokenizer.eos_token_id)
            self._stop.discard(None)
            if not self._stop or not self.tokenizer.chat_template:
                raise ValueError("缺少结束符或聊天模板")
            self._initial = self.digest()
            if self._initial["base"] != expected:
                raise ValueError("启动前 9B 摘要变化")
            self._servers = model.Servers(
                self._paths,
                {"base": expected, "policy": self._initial["adapter"]},
                seed=self.seed,
                groups={"base": devices},
            )

    return Engine9()


@contextmanager
def engines(v, root: Path, ids: list[str], fingerprints: dict):
    if len(ids) != 8:
        raise ValueError("需要八张已分配的 GPU")
    v.servers._devices({"4": ids[:4], "9": ids[4:]})
    root = root.expanduser().resolve(strict=True)
    if verify(v, root) != fingerprints:
        raise ValueError("双模型修订或摘要与批次计划不符")
    with ExitStack() as stack:
        small = stack.enter_context(v.model.Engine(_folder(root, "4"), pp.SEED, devices=ids[:4]))
        fp4 = small.digest()
        if (
            fp4["base"] != fingerprints["4"]["sha256"]
            or fp4["tokenizer"] != fingerprints["4"]["tokenizer"]
        ):
            raise ValueError("4B 引擎摘要不符")
        large = stack.enter_context(
            _engine9(v.model, _folder(root, "9"), ids[4:], fingerprints["9"]["sha256"])
        )
        fp9 = large.digest()
        if fp9["base"] != fingerprints["9"]["sha256"] or fp9["tokenizer"] != fp4["tokenizer"]:
            raise ValueError("9B 引擎摘要不符或两模型分词器不同")
        yield {"4": small, "9": large}


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "fetch", "verify"])
    parser.add_argument("--root", type=Path)
    args = parser.parse_args(argv)
    if args.action != "plan" and args.root is None:
        parser.error("需指定仓库外的 --root")
    v = pp.modules(REPO, files=FILES)
    for key, spec in _specs(v).items():
        total = sum(entry[0] for entry in spec["files"].values())
        print(NAMES[key], spec["revision"], total, "bytes", flush=True)
    if args.action == "fetch":
        _fetch(v, args.root)
    if args.action != "plan":
        print(json.dumps(verify(v, args.root), sort_keys=True))


if __name__ == "__main__":
    main()
