"""G03 双模型 CPU 自检。临时目录仅含合成文件，服务和分词器均为本地替身。"""

import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import prefix_probe as pp

if __package__:
    from . import dual_models as dm
else:
    import dual_models as dm

REPO = Path(__file__).resolve().parents[1]
IDS = list("01234567")


class Tokenizer:
    chat_template, eos_token_id, special_tokens_map = "chat", 2, {}
    backend_tokenizer = SimpleNamespace(to_str=lambda: "fake")

    def apply_chat_template(self, *args, **kwargs):
        return [1]

    def decode(self, *args, **kwargs):
        return "OK"


class Servers:
    def __init__(self, paths, versions, *, seed, groups, endpoints=None):
        self.path = Path(paths["base"])
        self.devices = groups["base"]
        self.closed = False

    def generate(self, role, payload):
        token = int(self.path.name[-2])
        return dict(
            output_ids=[token],
            meta_info=dict(
                prompt_tokens=1,
                finish_reason=dict(type="length"),
                output_token_logprobs=[(-1.0, token, None)],
            ),
        )

    def close(self):
        self.closed = True


class DualModelTest(unittest.TestCase):
    def setUp(self):
        self.v = pp.modules(REPO, files=dm.FILES)
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.specs = dm._specs(self.v)
        self.folders = {}
        for key, spec in self.specs.items():
            location = self.folders[key] = self.root / f"Qwen3.5-{key}B"
            location.mkdir()
            (location / "config.json").write_text(
                json.dumps(dict(model_type="qwen3_5", text_config=dict(vocab_size=16, eos_token_id=2)))
            )
            (location / "model.safetensors").write_bytes(key.encode())
            (location / "tokenizer.json").write_bytes(b"fake")
            spec["files"] = {p.name: self.signature(p) for p in location.iterdir()}
        self.enterContext(patch.object(dm, "_specs", return_value=self.specs))
        self.enterContext(
            patch.object(
                self.v.model,
                "_parameter_count",
                side_effect=lambda p: {"4": 4659865088, "9": 9653104368}[p.name[-2]],
            )
        )
        self.enterContext(patch.object(self.v.model, "_tokenizer", return_value=Tokenizer()))
        self.enterContext(patch.object(self.v.model, "Servers", Servers))
        # 保留真实进程 CUDA_VISIBLE_DEVICES 为空，仅隔离设备编号验证的环境读。
        self.enterContext(patch.object(self.v.servers, "os", SimpleNamespace(environ={})))

    @staticmethod
    def signature(path):
        data = path.read_bytes()
        if path.name == "config.json":
            blob = f"blob {len(data)}\0".encode() + data
            return [len(data), "git:" + hashlib.sha1(blob).hexdigest()]
        return [len(data), hashlib.sha256(data).hexdigest()]

    def test_engines_are_separate_and_v3_is_unchanged(self):
        fp = dm.verify(self.v, self.root)
        self.assertEqual(set(fp), {"4", "9"})
        self.assertNotEqual(fp["4"]["sha256"], fp["9"]["sha256"])
        self.assertNotIn(str(self.root), json.dumps(fp))
        with dm.engines(self.v, self.root, IDS, fp) as engines:
            for key, ids in (("4", IDS[:4]), ("9", IDS[4:])):
                e = engines[key]
                self.assertIsInstance(e, self.v.model.Engine)
                self.assertEqual(e._servers.devices, ids)
                self.assertEqual(e._servers.path, self.folders[key])
                self.assertEqual(e.digest()["base"], fp[key]["sha256"])
                self.assertEqual(e.generate([], seed=11, max_new_tokens=1)["generated_ids"], [int(key)])
            with self.assertRaisesRegex(ValueError, "规模"):
                self.v.model._inspect(self.folders["9"])
        self.assertTrue(all(e._servers.closed for e in engines.values()))

    def test_changed_ids_or_revision(self):
        fp = dm.verify(self.v, self.root)
        for ids in (IDS[:4], IDS[:7] + ["0"], IDS[:7] + ["x"]):
            with self.assertRaises(ValueError), dm.engines(self.v, self.root, ids, fp):
                self.fail()
        fp["9"]["revision"] = fp["4"]["revision"]
        with self.assertRaises(ValueError), dm.engines(self.v, self.root, IDS, fp):
            self.fail()

    def test_wrong_scale_or_family_or_quantized_even_with_matching_hash(self):
        file = self.folders["9"] / "config.json"
        original = file.read_text()
        for update in (
            dict(model_type="qwen3"),
            dict(quantization_config={}),
            dict(text_config=dict(vocab_size=16, quantization_config={})),
        ):
            file.write_text(json.dumps(json.loads(original) | update))
            self.specs["9"]["files"][file.name] = self.signature(file)
            with self.assertRaises(ValueError):
                dm.verify(self.v, self.root)
        file.write_text(original)
        self.specs["9"]["files"][file.name] = self.signature(file)
        with (
            patch.object(self.v.model, "_parameter_count", return_value=4659865088),
            self.assertRaises(ValueError),
        ):
            dm.verify(self.v, self.root)

    def test_tamper_after_check(self):
        fp = dm.verify(self.v, self.root)
        for key in self.folders:
            for name in ("tokenizer.json", "model.safetensors", "config.json"):
                file = self.folders[key] / name
                original = file.read_bytes()
                file.write_bytes(b"x" * len(original))
                with self.assertRaises(ValueError), dm.engines(self.v, self.root, IDS, fp):
                    self.fail()
                file.write_bytes(original)

    def test_no_overwrite_and_no_extra_or_linked_files(self):
        with patch.object(self.v.models, "stage", side_effect=AssertionError):
            dm._fetch(self.v, self.root)
            extra = self.folders["4"] / "extra"
            extra.write_bytes(b"")
            with self.assertRaises(ValueError):
                dm._fetch(self.v, self.root)
            extra.unlink()
            link = self.folders["9"] / "tokenizer.json"
            link.unlink()
            link.symlink_to(self.folders["4"] / link.name)
            with self.assertRaises(ValueError):
                dm.verify(self.v, self.root)

    def test_fetch_only_missing_9b_from_lock(self):
        target = self.root / "new"
        target.mkdir()
        shutil.copytree(self.folders["4"], target / self.folders["4"].name)

        def download(*, repo_id, revision, local_dir, allow_patterns, token, max_workers):
            self.assertEqual(repo_id, "Qwen/Qwen3.5-9B")
            self.assertEqual(revision, "c202236235762e1c871ad0ccb60c8ee5ba337b9a")
            self.assertEqual(set(allow_patterns), set(self.specs["9"]["files"]))
            self.assertFalse(token)
            shutil.copytree(self.folders["9"], local_dir)

        hub = SimpleNamespace(snapshot_download=download)
        with patch.dict(sys.modules, {"huggingface_hub": hub}):
            dm._fetch(self.v, target)
        self.assertEqual(dm.verify(self.v, target), dm.verify(self.v, self.root))

    def test_reject_malformed_config(self):
        config = self.folders["9"] / "config.json"
        config.write_text('{"model_type": "qwen3"}')
        self.specs["9"]["files"][config.name] = self.signature(config)
        with self.assertRaises(ValueError):
            dm.verify(self.v, self.root)

    def test_different_runtime_tokenizers(self):
        fp = dm.verify(self.v, self.root)
        other = Tokenizer()
        other.chat_template = "different"
        with patch.object(self.v.model, "_tokenizer", side_effect=[Tokenizer(), other]):
            with self.assertRaisesRegex(ValueError, "分词器"), dm.engines(self.v, self.root, IDS, fp):
                self.fail()

    def test_second_launch_failure_closes_first(self):
        fp = dm.verify(self.v, self.root)
        instances = []

        def launch(*args, **kwargs):
            if instances:
                raise RuntimeError("启动失败")
            instances.append(Servers(*args, **kwargs))
            return instances[0]

        with (
            patch.object(self.v.model, "Servers", launch),
            self.assertRaisesRegex(RuntimeError, "启动失败"),
        ):
            with dm.engines(self.v, self.root, IDS, fp):
                self.fail()
        self.assertTrue(instances[0].closed)


if __name__ == "__main__":
    unittest.main()
