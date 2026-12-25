"""One worker per complete, explicitly allocated GPU group. No scheduler calls."""

import argparse
import errno
import hashlib
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
import tempfile
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path

from .dispatch import Queue, _atomic, _lock, validate_group
from .plan import DOMAINS, expand
from .report import publish
from .runtime import Handler, isolated_job, read


def offline():
    os.umask(0o077)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        WANDB_MODE="disabled",
    )
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(var, "1")


def version():
    h = hashlib.sha256()
    for file in sorted(Path(__file__).parent.glob("*.py")):
        h.update(file.name.encode() + file.read_bytes())
    h.update(
        (Path(__file__).resolve().parents[1] / "scripts" / "unpack.py").read_bytes()
    )
    return h.hexdigest()


def data_pin(folder):
    from .harness import pin

    return pin(folder, folder.name)


def load_run(root):
    cfg = read(root / "campaign.json")
    expected = hashlib.sha256((root / "campaign.json").read_bytes()).hexdigest()
    if (root / ".dispatch" / "campaign.sha256").read_text() != expected:
        raise ValueError("campaign parameters changed")
    if cfg["revision"] != version():
        raise ValueError("source changed, use original code or a fresh campaign")
    if cfg["scope"] != "demo":
        validate_group(cfg.get("gpus_per_job"), cfg.get("actor_gpus"))
        if not (root / ".dispatch/state.json").is_file():
            raise ValueError("missing campaign queue")
        limits = Queue(root).info()["limits"]
        if any(cfg[k] != limits.get(k) for k in ("gpus_per_job", "actor_gpus")):
            raise ValueError("GPU allocation differs from campaign initialization")
        for d in DOMAINS:
            if cfg["pins"][d] != data_pin(Path(cfg["data"]) / d):
                raise ValueError("prepared material changed")
    return cfg


def _model_family(path, expected, name):
    config = path / "config.json"
    if (
        not config.is_file()
        or read(config).get("model_type") != expected
        or not any(p.is_file() for p in path.glob("*.safetensors"))
    ):
        raise ValueError(f"local {name} config and safetensors weights required")


def init(args):
    root = args.root.resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("store campaign outside checkout")
    cfg = dict(
        scope="demo",
        revision=version(),
        batch=uuid.uuid4().hex[:12],
        reserve=False,
        final=False,
        external={},
    )
    if args.action != "demo":
        validate_group(args.gpus_per_job, args.actor_gpus)
        _model_family(args.model, "qwen3_5", "Qwen3.5-4B")
        if args.alternate:
            _model_family(args.alternate, "qwen3", "Qwen3-8B")
        if (
            args.max_jobs < 1
            or not args.gpu_hours > 0
            or not math.isfinite(args.gpu_hours)
        ):
            raise ValueError("budget")
        from scripts import unpack

        final = bool(args.holdout or args.bundled_holdout)
        if final and args.scope != "full":
            raise ValueError("target only available for full study")
        if args.bundled_holdout:
            archive = unpack.BUNDLES / "holdout.tar.gz"
            if archive.is_symlink() or not archive.is_file():
                raise ValueError("Missing or invalid bundled holdout archive")
        if args.external and not final:
            raise ValueError("direct transfer requires final lock")
        if args.deadline is not None and (
            not math.isfinite(args.deadline) or args.deadline <= time.time()
        ):
            raise ValueError("deadline invalid or expired")
        if args.p_budget < 0:
            raise ValueError("invalid P allowance")
        cfg.update(
            max_steps=args.max_steps,
            p_budget=args.p_budget,
            scope=args.scope,
            gpus_per_job=args.gpus_per_job,
            actor_gpus=args.actor_gpus,
            data=str(args.data.resolve() if args.data else root / "inputs" / "sources"),
            model=str(args.model.resolve()),
            reserve=not args.no_reserve and args.scope == "full",
            pins={},
            final=final,
            bundled_holdout_sha256=unpack.checksum(unpack.BUNDLES, "holdout")
            if args.bundled_holdout
            else None,
            holdout=str(args.holdout.resolve()) if args.holdout else None,
            alternate=str(args.alternate.resolve()) if args.alternate else None,
            external_manifest={},
        )
        if args.holdout and args.holdout.resolve() == Path(cfg["data"]):
            raise ValueError("separate raw storage required")
        for s in args.external:
            from .transfer import validate_external

            system, path = s.split("=", 1)
            if system not in ("mseval", "teambench"):
                raise ValueError("unknown system")
            cfg["external_manifest"][system] = validate_external(system, path)
            cfg["external"][system] = str(Path(path).resolve())
    if root.exists():
        raise FileExistsError(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        staged = None
        if cfg["scope"] != "demo":
            if args.data:
                source = Path(cfg["data"])
            else:
                stage = Path(
                    stack.enter_context(tempfile.TemporaryDirectory(dir=root.parent))
                )
                staged = stage / "inputs"
                source = unpack.install(unpack.BUNDLES, staged, "sources")
            for d in DOMAINS:
                f = source / d
                if not (f / "manifest.json").is_file() or f.is_symlink():
                    raise ValueError("prepare source first")
                cfg["pins"][d] = data_pin(f)
        root.mkdir(mode=0o700, exist_ok=False)
        if staged is not None:
            staged.rename(root / "inputs")
    q = Queue(root)
    if cfg["scope"] != "demo":
        q.limit(
            max_workers=args.max_jobs,
            gpus_per_job=args.gpus_per_job,
            actor_gpus=args.actor_gpus,
            gpu_hours=args.gpu_hours,
            deadline=args.deadline,
        )
    data = json.dumps(cfg, sort_keys=True).encode()
    _atomic(
        root / ".dispatch" / "campaign.sha256",
        hashlib.sha256(data).hexdigest().encode(),
    )
    _atomic(root / "campaign.json", data)
    print("campaign", cfg["batch"], cfg["scope"], flush=True)
    return cfg


def _visible_devices(cfg):
    if not re.fullmatch(r"[1-9][0-9]*", os.environ.get("CPUS_PER_JOB", "24")):
        raise ValueError("CPUS_PER_JOB must be a positive integer")
    minimum = 3 * cfg["actor_gpus"] + 2
    if int(os.environ.get("CPUS_PER_JOB", "24")) < minimum:
        raise ValueError(
            f"CPUS_PER_JOB must be at least {minimum} to schedule the local Ray actors"
        )
    for key in ("gpus_per_job", "actor_gpus"):
        if int(os.environ.get(key.upper(), cfg[key])) != cfg[key]:
            raise ValueError(f"{key.upper()} differs from fixed campaign allocation")
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    # veRL 0.8's SGLang launcher converts Ray device IDs with int().
    # A UUID cannot be replaced with an assumed 0..N-1 mask safely.
    if len(set(devices)) != len(devices) or not all(
        re.fullmatch(r"0|[1-9][0-9]*", d) for d in devices
    ):
        raise ValueError(
            "Set CUDA_VISIBLE_DEVICES to distinct assigned numeric IDs only"
        )
    if len(devices) < cfg["gpus_per_job"]:
        raise ValueError(f"No complete group of {cfg['gpus_per_job']} GPUs available")
    return devices


def _probe_cuda():
    """Resolve local ordinals to physical UUIDs without creating CUDA contexts."""
    import ctypes as ct

    driver = ct.CDLL("libcuda.so.1")

    def call(fn, *args):
        status = fn(*args)
        if status:
            raise RuntimeError(f"{fn.__name__} failed with CUDA status {status}")

    call(driver.cuInit, 0)
    count = ct.c_int()
    call(driver.cuDeviceGetCount, ct.byref(count))
    ids = []
    for ordinal in range(count.value):
        device, major, minor = ct.c_int(), ct.c_int(), ct.c_int()
        identity = (ct.c_ubyte * 16)()
        call(driver.cuDeviceGet, ct.byref(device), ordinal)
        call(driver.cuDeviceGetUuid, ct.byref(identity), device)
        call(driver.cuDeviceComputeCapability, ct.byref(major), ct.byref(minor), device)
        if major.value < 8:
            raise RuntimeError(f"GPU {ordinal} lacks native BF16")
        ids.append(bytes(identity).hex())
    return ids


def _device_uuids():
    # Keep CUDA entirely out of the long-lived queue process.
    code = (
        "import json\nfrom vs.cli import _probe_cuda\nprint(json.dumps(_probe_cuda()))"
    )
    return json.loads(subprocess.check_output([sys.executable, "-c", code], timeout=60))


@contextmanager
def _exclusive_gpus(root, ids):
    """Lock each UUID across local launches and across containers sharing RUN."""
    with ExitStack() as locks:
        for identity in sorted(ids):
            path = root / ".dispatch" / f"gpu-{identity}.lock"
            if not locks.enter_context(_lock(path, blocking=False)):
                raise RuntimeError(f"GPU {identity} already in use by this campaign")
            lock = locks.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM))
            try:
                lock.bind("\0VerifierScientist.gpu." + identity)
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE:
                    raise
                raise RuntimeError(
                    f"GPU {identity} already in use by another worker"
                ) from exc
        yield


def run(root, once=False, idle=5):
    cfg = load_run(root)
    if cfg["scope"] == "demo":
        return _work(root, cfg, once, idle)
    devices = _visible_devices(cfg)
    if len(devices) != cfg["gpus_per_job"]:
        raise ValueError("Expose exactly one complete GPU group per worker")
    ids = _device_uuids()
    if len(ids) != len(devices) or len(set(ids)) != len(devices):
        raise RuntimeError("CUDA did not expose the entire group as distinct GPUs")
    with _exclusive_gpus(root, ids):
        return _work(root, cfg, once, idle)


def _work(root, cfg, once, idle):
    demo = cfg["scope"] == "demo"
    q = Queue(root)
    prev = None

    def tick():
        nonlocal prev
        state = q.status()
        if state == prev:
            return
        expand(
            q,
            scope=cfg["scope"],
            reserve=cfg["reserve"],
            extra_worker=bool(cfg.get("alternate")),
            final=cfg["final"],
            external=tuple(cfg["external"]),
            cap=cfg.get("max_steps", 256),
            p_budget=cfg.get("p_budget", 4352),
        )
        prev = state
        try:
            publish(q, cfg["batch"], demo)
        except OSError as exc:
            print(
                "Local aggregate report pending:", type(exc).__name__, file=sys.stderr
            )

    q.run(
        Handler(q, cfg) if demo else isolated_job(q, cfg),
        once=once,
        tick=tick,
        idle_seconds=0 if demo else idle,
        exit_when_complete=True,
        poll_seconds=0.25 if demo else 10,
    )
    with _lock(root / ".dispatch/scan.lock"):
        tick()
    state = q.status()
    print(
        "summary",
        cfg["batch"],
        dict(done=sum(v == "done" for v in state.values()), total=len(state)),
        flush=True,
    )
    if "incomplete" in state or any(v in ("failed", "skipped") for v in state.values()):
        return 2
    if not once and (
        any(v == "pending" for v in state.values())
        or (
            cfg.get("scope") == "full"
            and state.get("release") != "done"
            and "running" not in state.values()
        )
    ):
        return 3
    return 0


def launch(args):
    root = args.root.resolve()
    cfg = load_run(root)
    if cfg["scope"] == "demo":
        raise ValueError("use demo directly")
    devices = _visible_devices(cfg)
    width = cfg["gpus_per_job"]
    cap = Queue(root).info()["limits"]["max_workers"]
    count = min(len(devices) // width, cap)
    unused = devices[count * width :]
    if unused:
        print(
            f"{len(unused)} GPUs unused (group size {width}, MAX_JOBS={cap}): "
            + ",".join(unused),
            file=sys.stderr,
            flush=True,
        )
    procs = []
    try:
        for start in range(0, count * width, width):
            group = ",".join(devices[start : start + width])
            procs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "vs",
                        "worker",
                        "--root",
                        str(root),
                        "--idle",
                        str(args.idle),
                    ],
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=group),
                )
            )
        return max([0] + [abs(p.wait()) for p in procs])
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()


def main(argv=None):
    offline()
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for action in ("demo", "init", "worker", "launch", "report"):
        a = subs.add_parser(action)
        a.add_argument("--root", required=True, type=Path)
        if action in ("worker", "demo"):
            a.add_argument("--once", action="store_true")
        if action in ("worker", "launch"):
            a.add_argument("--idle", type=int, default=900)
        if action == "init":
            a.add_argument("--model", type=Path, required=True)
            a.add_argument(
                "--data",
                type=Path,
                help="Prepared sources directory. Defaults to bundled inputs.",
            )
            a.add_argument(
                "--max-jobs", type=int, required=True, help="concurrent groups"
            )
            a.add_argument("--gpus-per-job", type=int, default=8)
            a.add_argument("--actor-gpus", type=int, default=4)
            a.add_argument("--gpu-hours", type=float, required=True)
            a.add_argument("--deadline", type=float, help="Unix UTC seconds")
            a.add_argument(
                "--max-steps", type=int, choices=(32, 64, 128, 256), default=256
            )
            a.add_argument("--p-budget", type=int, default=4352)
            a.add_argument("--scope", choices=("pilot", "full"), default="full")
            a.add_argument("--no-reserve", action="store_true")
            target = a.add_mutually_exclusive_group()
            target.add_argument(
                "--bundled-holdout",
                action="store_true",
                help="Unpack the bundled target archive only after seal",
            )
            target.add_argument(
                "--holdout",
                type=Path,
                help="Authorizes automatic target export only after lock",
            )
            a.add_argument("--alternate", type=Path)
            a.add_argument(
                "--external", action="append", default=[], metavar="SYSTEM=FOLDER"
            )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.action in ("demo", "init"):
        init(args)
        if args.action == "init":
            return 0
    if args.action == "launch":
        return launch(args)
    if args.action == "report":
        c = load_run(root)
        publish(Queue(root), c["batch"], c["scope"] == "demo")
        return 0
    return run(root, args.once, getattr(args, "idle", 0))
