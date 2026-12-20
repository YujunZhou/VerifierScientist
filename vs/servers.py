"""仅在分配的卡上启动 SGLang TP1。进程间只传本机端口和短期凭据。"""

from __future__ import annotations

import atexit
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, closing, suppress
import ctypes
from http.client import HTTPConnection
from importlib.metadata import version
from itertools import cycle
import json
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time


HOST = "127.0.0.1"
CONTEXT = 32768


def _request(port, key, route, body=None, timeout=600):
    # 禁用代理和重定向。所有入口都只接受整数端口，无外部 URL。
    with closing(HTTPConnection(HOST, port, timeout=timeout)) as conn:
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        if body is None:
            conn.request("GET", route, headers=headers)
        else:
            conn.request("POST", route, json.dumps(body, allow_nan=False), headers)
        response = conn.getresponse()
        if response.status == 503 and route == "/health_generate":
            raise ConnectionError("模型仍在预热")
        if response.status != 200:
            raise RuntimeError(f"SGLang 端口 {port} {route} HTTP {response.status}")
        raw = response.read()
        return json.loads(raw) if raw else None


def _devices(groups):
    if any(not isinstance(ids, (list, tuple)) or not ids for ids in groups.values()):
        raise ValueError("每类服务至少分配一张 GPU")
    flat = [str(gpu) for ids in groups.values() for gpu in ids]
    if len(set(flat)) != len(flat) or not all(
        re.fullmatch(r"(?:0|[1-9][0-9]*|(?:GPU|MIG)-[a-fA-F0-9-]+)", gpu)
        for gpu in flat
    ):
        raise ValueError("GPU 编号格式无效或重复分配")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and not set(flat) <= {s.strip() for s in visible.split(",")}:
        raise ValueError("GPU 编号不属于当前分配")


def _reserve(stack):
    sock = stack.enter_context(socket.socket())
    sock.bind((HOST, 0))
    return sock


def _exec_server(owner, args):
    # 与 SGLang 的 scheduler 子进程相同，在 Linux 上绑定父进程寿命。
    # 在新解释器中执行，避免多线程进程使用 preexec_fn。
    if (
        args[:2] != ["-m", "sglang.launch_server"]
        or ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) != 0
        or os.getppid() != owner
    ):
        raise SystemExit("无法绑定本机 SGLang 服务与控制进程")
    os.execv(sys.executable, [sys.executable, *args])


def _launch(gpu, ports, path, tokenizer, digest, seed, config):
    port, grpc, nccl = ports
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(gpu),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
        SGLANG_GRPC_PORT=str(grpc),
        SGLANG_ENABLE_GRPC="0",
        SGLANG_USE_MODELSCOPE="0",
        SGLANG_RETURN_ORIGINAL_LOGPROB="0",
    )
    # tp_worker.max_req_input_len = context_len - 6，调度器要求严格小于它。
    # 留出内部边界，用户可见的总长限制仍由客户端按 32768 执行。
    command = [
        sys.executable,
        __file__,
        str(os.getpid()),
        "-m",
        "sglang.launch_server",
        "--config",
        config,
        "--host",
        HOST,
        "--port",
        str(port),
        "--nccl-port",
        str(nccl),
        "--model-path",
        path,
        "--tokenizer-path",
        tokenizer,
        "--device",
        "cuda",
        "--dtype",
        "bfloat16",
        "--load-format",
        "safetensors",
        "--tp-size",
        "1",
        "--mem-fraction-static",
        "0.8",
        "--context-length",
        str(CONTEXT + 8),
        "--weight-version",
        digest,
        "--random-seed",
        str(seed % (1 << 32)),
        "--enable-deterministic-inference",
        "--skip-tokenizer-init",
        "--disable-radix-cache",
        "--disable-cuda-graph",
        "--log-level",
        "warning",
        "--log-level-http",
        "warning",
    ]
    return subprocess.Popen(command, env=env, start_new_session=True)


class Servers:
    def __init__(self, paths, versions, *, groups=None, seed=11, endpoints=None):
        self._paths, self._versions = paths, versions
        self._lock = threading.Lock()
        self._processes = {}
        self._closed = False
        self._owner = os.getpid()
        if endpoints is None:
            _devices(groups)
            if version("sglang") != "0.5.12":
                raise RuntimeError("需要 SGLang 0.5.12")
            self._key = secrets.token_hex(32)
            self._ports = {role: [] for role in paths}
            atexit.register(self.close)
            try:
                self._start(groups, seed)
            except BaseException:
                self.close()
                raise
        else:
            self._key, ports = endpoints["key"], endpoints["ports"]
            if (
                set(endpoints) != {"key", "ports"}
                or not re.fullmatch("[0-9a-f]{64}", self._key)
                or set(ports) != set(paths)
                or any(not isinstance(ps, list) or not ps for ps in ports.values())
            ):
                raise ValueError("本地服务配置无效")
            flat = [p for ps in ports.values() for p in ps]
            if any(type(p) is not int or not 0 < p <= 65535 for p in flat) or len(
                set(flat)
            ) != len(flat):
                raise ValueError("本地端口无效或重复")
            self._ports = {role: ps.copy() for role, ps in ports.items()}
            for role, ps in self._ports.items():
                for port in ps:
                    self._verify(role, port)
        self._next = {role: cycle(ports) for role, ports in self._ports.items()}

    def _start(self, groups, seed):
        # 先为所有副本同时占位。只在各进程即将启动时释放其三个端口。
        with ExitStack() as stack:
            config = stack.enter_context(
                tempfile.NamedTemporaryFile("w", suffix=".yaml")
            )
            json.dump(
                {"api-key": self._key, "admin-api-key": secrets.token_hex(32)}, config
            )
            config.flush()
            jobs = [
                (role, gpu, [_reserve(stack) for _ in range(3)])
                for role, devices in groups.items()
                for gpu in devices
            ]
            for role, gpu, sockets in jobs:
                ports = [sock.getsockname()[1] for sock in sockets]
                for sock in sockets:
                    sock.close()
                self._processes[ports[0]] = _launch(
                    gpu,
                    ports,
                    self._paths[role],
                    self._paths["base"],
                    self._versions[role],
                    seed,
                    config.name,
                )
                self._ports[role].append(ports[0])
            cancel = threading.Event()
            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                futures = [
                    pool.submit(self._ready, role, port, cancel)
                    for role, ports in self._ports.items()
                    for port in ports
                ]
                try:
                    for future in as_completed(futures):
                        future.result()
                finally:
                    cancel.set()
            self.check()

    def _verify(self, role, port):
        info = _request(port, self._key, "/model_info", timeout=10)
        if (
            info.get("model_path") != self._paths[role]
            or info.get("tokenizer_path") != self._paths["base"]
            or info.get("weight_version") != self._versions[role]
            or not info.get("is_generation")
        ):
            raise RuntimeError(f"端口 {port} 的模型、分词器或版本不符")

    def _ready(self, role, port, cancel):
        deadline = time.monotonic() + 900
        while not cancel.is_set():
            self.check()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"SGLang 端口 {port} 启动超时")
            try:
                _request(port, self._key, "/health_generate", timeout=10)
            except OSError:
                cancel.wait(1)
            else:
                self._verify(role, port)
                return

    def endpoints(self):
        self.check()
        return {
            "key": self._key,
            "ports": {k: v.copy() for k, v in self._ports.items()},
        }

    def check(self):
        if self._closed:
            raise RuntimeError("推理服务已关闭")
        for port, process in self._processes.items():
            status = process.poll()
            if status is not None:
                raise RuntimeError(f"SGLang 端口 {port} 提前退出，退出码 {status}")

    def generate(self, role, payload):
        self.check()
        with self._lock:
            port = next(self._next[role])
        reply = _request(port, self._key, "/generate", payload)
        if reply["meta_info"].get("weight_version") != self._versions[role]:
            raise RuntimeError("SGLang 返回了错误的权重版本")
        return reply

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
        if not self._processes or os.getpid() != self._owner:
            atexit.unregister(self.close)
            return
        # 独立会话内，包括主进程提前退出时残留的调度器子进程。
        processes = list(self._processes.values())
        for process in processes:
            with suppress(ProcessLookupError):
                process.terminate()
        deadline = time.monotonic() + 6
        for process in processes:
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=max(0, deadline - time.monotonic()))
        for process in processes:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
        for process in processes:
            process.wait(timeout=10)
        atexit.unregister(self.close)


if __name__ == "__main__":
    _exec_server(int(sys.argv[1]), sys.argv[2:])
