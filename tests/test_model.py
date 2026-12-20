"""CPU 合成测试。替换进程、网络、分词器和权重读取，不启动任何服务。"""

from concurrent.futures import ThreadPoolExecutor
from itertools import count
import json
from pathlib import Path
import signal
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from vs.model import Engine, model_digest
from vs.servers import _exec_server, _request


MESSAGES = [{"role": "user", "content": "hello"}]


class Tokenizer:
    chat_template = "test template"
    eos_token_id = 0
    special_tokens_map = {"eos_token": "end"}
    backend_tokenizer = Mock()

    def __init__(self):
        self.backend_tokenizer.to_str.return_value = "test tokenizer"

    def apply_chat_template(self, messages, **options):
        self.options = options
        return [2, 3, 4]

    def encode(self, label, **kwargs):
        return ["HLA?".index(label) + 10]

    def decode(self, ids, **kwargs):
        return " ".join(str(i) for i in ids if i)


def option(command, key):
    return command[command.index(key) + 1]


class ModelTest(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.base, self.policy = Path(tmp) / "base", Path(tmp) / "policy"
        for path in (self.base, self.policy):
            path.mkdir()
            (path / "config.json").write_text(
                json.dumps(dict(model_type="qwen3_5", text_config=dict(vocab_size=80)))
            )
            (path / "model.safetensors").write_text(path.name)
        self.enterContext(patch.dict("os.environ", CUDA_VISIBLE_DEVICES="2,4,6,7"))
        self.size = self.enterContext(
            patch("vs.model._parameter_count", return_value=4_660_000_000)
        )
        self.enterContext(
            patch("vs.model._tokenizer", side_effect=lambda root: Tokenizer())
        )
        self.enterContext(patch("vs.servers.version", return_value="0.5.12"))
        self.kill = self.enterContext(patch("vs.servers.os.killpg"))
        self.procs, self.info, self.calls = [], {}, []
        self.spawn = self.enterContext(
            patch("vs.servers.subprocess.Popen", side_effect=self._spawn)
        )
        self.client = self.enterContext(
            patch("vs.servers._request", side_effect=self._serve)
        )
        ports = count(43111)

        def reserve(stack):
            sock = Mock()
            sock.getsockname.return_value = ("127.0.0.1", next(ports))
            return sock

        self.enterContext(patch("vs.servers._reserve", side_effect=reserve))
        self.boot, self.parallel = None, None

    def _spawn(self, command, *, env, start_new_session):
        self.assertTrue(start_new_session)
        self.assertEqual(command[3:5], ["-m", "sglang.launch_server"])
        self.assertEqual(option(command, "--host"), "127.0.0.1")
        self.assertEqual(option(command, "--tp-size"), "1")
        self.assertEqual(option(command, "--load-format"), "safetensors")
        self.assertEqual(option(command, "--dtype"), "bfloat16")
        self.assertGreaterEqual(int(option(command, "--context-length")), 32774)
        self.assertIn("--enable-deterministic-inference", command)
        self.assertIn("--skip-tokenizer-init", command)
        self.assertNotIn("--trust-remote-code", command)
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")
        self.assertEqual(env["TRANSFORMERS_OFFLINE"], "1")
        self.assertEqual(env["SGLANG_RETURN_ORIGINAL_LOGPROB"], "0")
        config = json.loads(Path(option(command, "--config")).read_text())
        self.assertNotEqual(config["api-key"], config["admin-api-key"])
        port = int(option(command, "--port"))
        self.info[port] = dict(
            model_path=option(command, "--model-path"),
            tokenizer_path=option(command, "--tokenizer-path"),
            weight_version=option(command, "--weight-version"),
            is_generation=True,
        )
        proc = Mock(pid=60001 + len(self.procs))
        proc.poll.return_value = None
        self.procs.append(proc)
        return proc

    def _serve(self, port, key, route, body=None, **kwargs):
        if route == "/health_generate":
            if self.boot:
                self.boot.wait(timeout=3)
            return None
        if route == "/model_info":
            return self.info[port]
        self.assertEqual(route, "/generate")
        if self.parallel:
            self.parallel.wait(timeout=3)
        self.calls.append((port, body))
        ids = [8, 0][: body["sampling_params"]["max_new_tokens"]]
        meta = dict(
            prompt_tokens=len(body["input_ids"]),
            weight_version=self.info[port]["weight_version"],
            finish_reason=dict(type="length" if len(ids) == 1 else "stop"),
            output_token_logprobs=[
                [-i - 0.25, token, None] for i, token in enumerate(ids)
            ],
        )
        if "token_ids_logprob" in body:
            meta["output_token_ids_logprobs"] = [
                [
                    [-2.1, 12, None],
                    [-1, 11, None],
                    [-3, 10, None],
                    [-3, 13, None],
                ]
            ]
        return dict(output_ids=ids, meta_info=meta)

    def engine(self, **kwargs):
        kwargs.setdefault("devices", [2, "4"])
        return self.enterContext(Engine(self.base, **kwargs))

    def test_parallel_boot_devices_isolation_and_cleanup(self):
        self.boot = threading.Barrier(3)
        engine = self.engine(policy_path=self.policy, policy_devices=[7])
        commands = self.spawn.call_args_list
        self.assertEqual(
            [c.kwargs["env"]["CUDA_VISIBLE_DEVICES"] for c in commands], ["2", "4", "7"]
        )
        ports = []
        for c in commands:
            ports += [
                option(c.args[0], "--port"),
                option(c.args[0], "--nccl-port"),
                c.kwargs["env"]["SGLANG_GRPC_PORT"],
            ]
            self.assertFalse(Path(option(c.args[0], "--config")).exists())
        self.assertEqual(len(set(ports)), 9)
        self.assertEqual(engine.digest()["adapter"], model_digest(self.policy))
        self.assertTrue(engine.smoke()["ok"])
        self.assertEqual(
            [Path(self.info[p]["model_path"]) for p, _ in self.calls],
            [self.base, self.policy, self.policy, self.base],
        )
        self.assertNotEqual(engine.digest()["base"], engine.digest()["adapter"])
        engine.close()
        engine.close()
        for p in self.procs:
            p.terminate.assert_called_once()
            self.kill.assert_any_call(p.pid, signal.SIGKILL)
            self.assertTrue(p.wait.called)
        with self.assertRaisesRegex(RuntimeError, "已关闭"):
            engine.generate(MESSAGES, seed=8)

    def test_concurrent_round_robin_and_attach(self):
        owner = self.engine()
        cfg = json.loads(json.dumps(owner.endpoints()))
        self.assertNotIn("admin", json.dumps(cfg))
        with Engine.attach(cfg) as client:
            self.assertEqual(self.spawn.call_count, 2)
            self.parallel = threading.Barrier(4)
            with ThreadPoolExecutor(max_workers=4) as workers:
                samples = list(
                    workers.map(lambda s: client.generate(MESSAGES, seed=s), range(4))
                )
            self.assertEqual([s["seed"] for s in samples], list(range(4)))
            self.assertCountEqual([p for p, _ in self.calls], list(self.info) * 2)
        self.parallel = None
        self.kill.assert_not_called()
        self.assertEqual(owner.generate(MESSAGES, seed=9)["text"], "8")

    def test_launch_guard_rejects_dead_controller(self):
        args = ["-m", "sglang.launch_server", "--host", "127.0.0.1"]
        with (
            patch("vs.servers.ctypes.CDLL") as library,
            patch("vs.servers.os.getppid", return_value=101),
            patch("vs.servers.os.execv") as launch,
        ):
            library.return_value.prctl.return_value = 0
            with self.assertRaises(SystemExit):
                _exec_server(100, args)
            launch.assert_not_called()
            _exec_server(101, args)
            library.return_value.prctl.assert_called_with(1, signal.SIGKILL, 0, 0, 0)
            self.assertEqual(launch.call_args.args[1][1:], args)

    def test_smoke_tolerates_roundoff_but_rejects_different_tokens(self):
        engine = self.engine()

        def drift(*args):
            reply = self._serve(*args)
            reply["meta_info"]["output_token_logprobs"][0][0] -= len(self.calls) * 1e-6
            if len(self.calls) == 7:
                reply["output_ids"][0] = 14
                reply["meta_info"]["output_token_logprobs"][0][1] = 14
            return reply

        self.client.side_effect = drift
        self.assertTrue(engine.smoke()["ok"])
        with self.assertRaisesRegex(RuntimeError, "采样结果"):
            engine.smoke()

    def test_local_endpoints_only_and_check_model_identity(self):
        engine = self.engine()
        cfg = engine.endpoints()
        cfg["servers"]["ports"]["base"][0] = "https://example.invalid"
        self.client.reset_mock()
        with self.assertRaises(ValueError):
            Engine.attach(cfg)
        self.client.assert_not_called()
        with self.assertRaises(ValueError):
            Engine.attach(dict(engine.endpoints(), servers=None, groups={"base": [2]}))
        self.assertEqual(self.spawn.call_count, 2)
        cfg = engine.endpoints()
        cfg["servers"]["host"] = "example.invalid"
        with self.assertRaises(ValueError):
            Engine.attach(cfg)
        self.client.assert_not_called()
        self.info[next(iter(self.info))]["weight_version"] = "unexpected"
        with self.assertRaisesRegex(RuntimeError, "版本不符"):
            Engine.attach(engine.endpoints())
        with self.assertRaisesRegex(RuntimeError, "权重版本"):
            engine.generate(MESSAGES, seed=8)

    def test_transport_never_follows_redirects(self):
        with patch("vs.servers.HTTPConnection") as connection:
            conn = connection.return_value
            conn.getresponse.return_value.status = 307
            with self.assertRaisesRegex(RuntimeError, "307"):
                _request(31000, "secret", "/generate", {"input_ids": [2]})
            connection.assert_called_once_with("127.0.0.1", 31000, timeout=600)
            conn.request.assert_called_once()
            conn.close.assert_called_once()

    def test_failed_start_kills_earlier_siblings(self):
        def launch(command, **kwargs):
            if self.procs:
                raise OSError("error starting replica")
            return self._spawn(command, **kwargs)

        self.spawn.side_effect = launch
        with self.assertRaisesRegex(OSError, "error starting"):
            self.engine()
        self.procs[0].terminate.assert_called_once()

    def test_failed_health_and_dead_replica(self):
        self.client.side_effect = RuntimeError("wrong service")
        with self.assertRaisesRegex(RuntimeError, "wrong service"):
            self.engine()
        for p in self.procs:
            self.assertTrue(p.wait.called)
        self.client.side_effect = self._serve
        engine = self.engine()
        self.procs[-1].poll.return_value = 5
        with self.assertRaisesRegex(RuntimeError, "提前退出"):
            engine.generate(MESSAGES, seed=8)

    def test_invalid_assignment_and_non_local_model(self):
        for ids in ([], [2, "2"], [0], ["2,4"], ["cuda:0"], [-1], "2"):
            with self.assertRaises(ValueError):
                self.engine(devices=ids)
        with self.assertRaises(ValueError):
            self.engine(policy_path=self.policy, policy_devices=["4"])
        with self.assertRaises(ValueError):
            self.engine(policy_path=self.policy)
        with self.assertRaises(FileNotFoundError):
            Engine("https://example.invalid/qwen", devices=[2])
        (self.base / "adapter_config.json").write_text("{}")
        with self.assertRaises(ValueError):
            self.engine()
        self.spawn.assert_not_called()

    def test_original_token_records_and_seed(self):
        e = self.engine()
        e.poll = Mock()
        seed = (1 << 59) + 835
        g = e.generate(MESSAGES, mode="policy", seed=seed, temperature=1.0)
        self.assertEqual(g["generated_ids"], [8, 0])
        self.assertEqual(g["prompt_ids"], [2, 3, 4])
        self.assertEqual(g["behavior_logprobs"], [-0.25, -1.25])
        self.assertEqual(g["finish_reason"], "eos")
        self.assertEqual(g["text"], "8")
        self.assertEqual(e.poll.call_count, 2)
        self.assertFalse(e.tokenizer.options["enable_thinking"])
        self.assertFalse(e.tokenizer.options["truncation"])
        self.assertTrue(e.tokenizer.options["add_generation_prompt"])
        params = self.calls[-1][1]["sampling_params"]
        self.assertEqual(params["sampling_seed"], seed)
        self.assertEqual(params["stop_token_ids"], [0])
        self.assertEqual(params["max_new_tokens"], 256)
        self.assertEqual(params["top_k"], 80)
        self.assertEqual(params["top_p"], 1.0)
        self.assertTrue(params["no_stop_trim"])
        greedy = e.generate(MESSAGES, seed=seed, temperature=0, max_new_tokens=1)
        self.assertEqual(greedy["behavior_logprobs"], [0.0])
        self.assertEqual(greedy["finish_reason"], "length")
        self.assertEqual(
            g, e.generate(MESSAGES, mode="policy", seed=seed, temperature=1.0)
        )

    def test_judge_scores_only_the_four_candidate_ids(self):
        engine = self.engine(policy_path=self.policy, policy_devices=[7])
        self.assertEqual(engine.classify_action(MESSAGES), "L")
        port, body = self.calls[-1]
        self.assertEqual(self.info[port]["model_path"], str(self.base))
        self.assertEqual(body["token_ids_logprob"], [10, 11, 12, 13])
        self.assertEqual(body["sampling_params"]["max_new_tokens"], 1)
        self.assertEqual(body["logprob_start_len"], len(body["input_ids"]))
        engine.tokenizer.encode = lambda *a, **kw: [10]
        with self.assertRaises(ValueError):
            engine.classify_action(MESSAGES)

    def test_bad_score_or_token_ids_are_rejected(self):
        e = self.engine()

        def corrupt(*args):
            reply = self._serve(*args)
            info = reply["meta_info"]
            if "output_token_ids_logprobs" in info:
                info["output_token_ids_logprobs"][0][0][0] = float("nan")
            else:
                info["output_token_logprobs"][-1][1] = 54
            return reply

        self.client.side_effect = corrupt
        with self.assertRaises(FloatingPointError):
            e.classify_action(MESSAGES)
        with self.assertRaisesRegex(RuntimeError, "输出不匹配"):
            e.generate(MESSAGES, seed=3)

    def test_bounds_and_context(self):
        engine = self.engine()
        for args in [
            dict(mode="policy", max_new_tokens=257),
            dict(max_new_tokens=2049),
            dict(mode="worker"),
            dict(temperature=-1),
            dict(temperature=float("inf")),
        ]:
            with self.assertRaises(ValueError):
                engine.generate(MESSAGES, seed=11, **args)
        with patch("vs.model.CONTEXT", 4):
            self.assertEqual(
                engine.generate(MESSAGES, seed=2)["finish_reason"], "context"
            )
            self.assertEqual(self.calls[-1][1]["sampling_params"]["max_new_tokens"], 1)
        with patch("vs.model.CONTEXT", 3), self.assertRaises(ValueError):
            engine.generate(MESSAGES, seed=2)

    def test_alternate_worker_and_digest(self):
        (self.base / "config.json").write_text(
            json.dumps(dict(model_type="qwen3", vocab_size=80))
        )
        self.size.return_value = 8_190_000_000
        engine = self.engine()
        self.assertTrue(engine.smoke()["ok"])
        with self.assertRaises(ValueError):
            engine.generate(MESSAGES, mode="policy", seed=11)
        before = engine.digest()
        (self.base / "model.safetensors").write_text("changed")
        self.assertNotEqual(before["base"], engine.digest()["base"])
        engine.tokenizer.chat_template += "x"
        self.assertNotEqual(before["tokenizer"], engine.digest()["tokenizer"])
        with self.assertRaisesRegex(RuntimeError, "冻结权重"):
            engine.smoke()
