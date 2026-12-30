"""仅 CPU。保留原始 Engine.generate/smoke，隔离权重、分词器、CUDA 与服务。"""

import io
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from parallel7 import backend as b


class TestBackend(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, MODELS="/tmp", clear=True))
        self.enterContext(patch("os.umask"))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.fetch = self.enterContext(patch.object(b.dual, "_fetch"))
        self.verify = self.enterContext(patch.object(b.dual, "verify", return_value={}))

    def test_staging_only(self):
        del os.environ["MODELS"]
        b.main(["plan"])
        for path in ("", "relative", str(b.ROOT)):
            os.environ["MODELS"] = path
            with self.assertRaises(ValueError):
                b.main(["fetch"])
        os.environ.update(MODELS="/tmp", JOB_ID="test")
        with self.assertRaises(RuntimeError):
            b.main(["fetch"])
        del os.environ["JOB_ID"]
        b.main(["verify"])
        with self.assertRaises(RuntimeError):
            b.main(["fetch"])
        self.fetch.assert_not_called()
        self.verify.assert_called_once_with(b.v, Path("/tmp").resolve())
        for key in b.OFFLINE:
            del os.environ[key]
        b.main(["fetch"])
        self.fetch.assert_called_once_with(b.v, Path("/tmp").resolve())

    def test_environment(self):
        versions = {"sglang": "0.5.12", "torch": "2.11.0+cu130", "transformers": "5.6.0"}
        cuda = SimpleNamespace(device_count=Mock(return_value=8))
        with (
            patch.object(sys, "version_info", (3, 11)),
            patch.object(b, "version", side_effect=versions.__getitem__),
            patch.dict(sys.modules, torch=SimpleNamespace(cuda=cuda)),
        ):
            with self.assertRaises(RuntimeError):
                b._devices()
            os.environ.update({k: "1" for k in b.OFFLINE})
            for bad in ("0,1,2", "0,1,2,3,4,5,6,0", "0,1,2,3,4,5,6,x"):
                os.environ["CUDA_VISIBLE_DEVICES"] = bad
                with self.assertRaises(ValueError):
                    b._devices()
            del os.environ["CUDA_VISIBLE_DEVICES"]
            self.assertEqual(b._devices(), list("01234567"))
            cuda.device_count.return_value = 7
            with self.assertRaises(RuntimeError):
                b._devices()
            versions["sglang"] = "0.5.11"
            cuda.device_count.return_value = 8
            with self.assertRaises(RuntimeError):
                b._devices()

    def simulate(self):
        m = b.v.model
        ids = list("76543210")
        self.enterContext(patch.object(b, "_devices", return_value=ids))
        self.enterContext(patch.object(m, "_directory", side_effect=Path))
        self.enterContext(patch.object(m, "model_digest", side_effect=lambda f: str(f)[-2]))
        tok = Mock(eos_token_id=248046, chat_template="fixed", special_tokens_map={})
        tok.backend_tokenizer.to_str.return_value = "T"
        tok.encode.return_value = [1]
        tok.apply_chat_template.return_value = [1, 2]
        tok.decode.return_value = "OK"
        self.enterContext(patch.object(m, "_tokenizer", return_value=tok))
        for obj, fn in ((m, "_inspect"), (b.dual, "_inspect9")):
            self.enterContext(patch.object(obj, fn, return_value=("qwen3_5", 250000, {248044})))
        digest = m._hash_json(["T", "fixed", {}, [248044, 248046]])
        self.verify.return_value = {k: dict(sha256=k, tokenizer=digest) for k in "49"}
        self.servers = {}

        def start(paths, versions, *, seed, groups, endpoints=None):
            self.assertIsNone(endpoints)
            self.assertEqual(seed, 11)
            server = Mock(devices=groups["base"])
            server.generate.return_value = dict(
                output_ids=[248044],
                meta_info=dict(
                    prompt_tokens=2,
                    finish_reason={"type": "stop"},
                    output_token_logprobs=[[-1.5, 248044, None]],
                ),
            )
            self.servers[versions["base"]] = server
            return server

        self.enterContext(patch.object(m, "Servers", side_effect=start))
        return tok

    def test_all_layouts_and_pairs(self):
        self.simulate()
        for kind, groups in (
            ("4", {"4": "76543210"}),
            ("9", {"9": "76543210"}),
            ("mix", {"4": "7654", "9": "3210"}),
        ):
            self.servers.clear()
            with b.engines(kind) as pool:
                self.assertEqual(set(self.servers), set(groups))
                self.assertEqual(pool.small is None, kind == "9")
                self.assertEqual(pool.large is None, kind == "4")
                for key, order in groups.items():
                    self.assertEqual(self.servers[key].devices, list(order))
                    self.assertEqual(self.servers[key].generate.call_count, 4)
                for pair in ("44", "49", "94", "99", "45"):
                    if not set(pair) <= set(groups):
                        with self.assertRaises(ValueError):
                            pool.select(pair)
                        continue
                    model = pool.select(pair)
                    for key, payload in zip(pair, ('{"request":"x"}', '{"task":"x"}')):
                        server = self.servers[key]
                        before = server.generate.call_count
                        reply = model.generate(
                            [{"role": "user", "content": payload}], seed=23, temperature=0.2
                        )
                        self.assertEqual(reply["finish_reason"], "eos")
                        self.assertEqual(server.generate.call_count, before + 1)
                        params = server.generate.call_args.args[1]["sampling_params"]
                        self.assertEqual(params["stop_token_ids"], [248044, 248046])
                        self.assertEqual(params["sampling_seed"], 23)
                        self.assertEqual(params["temperature"], 0.2)
                counts = {k: s.generate.call_count for k, s in self.servers.items()}
            for key, server in self.servers.items():
                self.assertEqual(server.generate.call_count, counts[key] + 4)
                server.close.assert_called_once()

    def test_reject_drift_and_release(self):
        tok = self.simulate()
        with self.assertRaisesRegex(ValueError, "停止符"):
            with b.engines("mix") as pool:
                pool.large._stop = set()
        for server in self.servers.values():
            server.close.assert_called_once()
        tok.encode.side_effect = [[1], [1, 2]]
        with self.assertRaisesRegex(ValueError, "M/R"):
            with b.engines("4"):
                self.fail("M/R 长度不符仍继续")
        self.servers["4"].close.assert_called_once()
        tok.encode.side_effect = None
        self.verify.return_value["9"]["tokenizer"] = "mismatch"
        with self.assertRaisesRegex(RuntimeError, "锁"):
            with b.engines("mix"):
                self.fail("摘要不符仍继续")
        for server in self.servers.values():
            server.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
