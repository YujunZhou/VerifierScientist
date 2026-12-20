"""Explicit campaign initialization. No default GPU allocation, scheduler calls or internet."""

import argparse
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import uuid
from .dispatch import Queue, _atomic, _lock
from .runtime import Handler, read, isolated_job
from .plan import DOMAINS, expand
from .report import publish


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
    return h.hexdigest()


def data_pin(folder):
    from .harness import pin

    return pin(folder, folder.name)


def load_run(root):
    cfg = read(root / "campaign.json")
    if cfg["revision"] != version():
        raise ValueError("source changed, use original code or a fresh campaign")
    if cfg["scope"] != "demo":
        for d in DOMAINS:
            if cfg["pins"][d] != data_pin(Path(cfg["data"]) / d):
                raise ValueError("prepared material changed")
    return cfg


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
        if not (args.model / "config.json").is_file() or not any(
            args.model.glob("*.safetensors")
        ):
            raise ValueError("local safetensors weights and config required")
        if (
            args.max_workers < 1
            or not args.gpu_hours > 0
            or args.gpu_hours == float("inf")
        ):
            raise ValueError("budget")
        if args.holdout and args.scope != "full":
            raise ValueError("target only available for full study")
        if args.external and not args.holdout:
            raise ValueError("direct transfer requires final lock")
        if args.deadline is not None and args.deadline <= time.time():
            raise ValueError("deadline expired")
        cfg.update(
            scope=args.scope,
            data=str(args.data.resolve()),
            model=str(args.model.resolve()),
            reserve=not args.no_reserve and args.scope == "full",
            pins={},
            final=bool(args.holdout),
            holdout=str(args.holdout.resolve()) if args.holdout else None,
            alternate=str(args.alternate.resolve()) if args.alternate else None,
            external_manifest={},
        )
        if args.holdout and args.holdout.resolve() == args.data.resolve():
            raise ValueError("separate raw storage required")
        for d in DOMAINS:
            f = args.data.resolve() / d
            if not (f / "manifest.json").is_file() or f.is_symlink():
                raise ValueError("prepare source first")
            cfg["pins"][d] = data_pin(f)
        for s in args.external:
            from .transfer import validate_external

            system, path = s.split("=", 1)
            if system not in ("mseval", "teambench"):
                raise ValueError("unknown system")
            cfg["external_manifest"][system] = validate_external(system, path)
            cfg["external"][system] = str(Path(path).resolve())
    root.mkdir(parents=True, exist_ok=False)
    q = Queue(root)
    if cfg["scope"] != "demo":
        q.limit(
            max_workers=args.max_workers,
            gpu_hours=args.gpu_hours,
            deadline=args.deadline,
        )
    _atomic(root / "campaign.json", json.dumps(cfg, sort_keys=True).encode())
    print("campaign", cfg["batch"], cfg["scope"], flush=True)
    return cfg


def run(root, once=False, idle=5):
    cfg = load_run(root)
    demo = cfg["scope"] == "demo"
    if not demo:
        import torch

        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            raise RuntimeError("Expose exactly one assigned native BF16 GPU per worker")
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
    if any(v == "failed" for v in state.values()):
        return 2
    if not once and any(v == "pending" for v in state.values()):
        return 3
    return 0


def launch(args):
    root = args.root.resolve()
    if load_run(root)["scope"] == "demo":
        raise ValueError("use demo directly")
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    devices = gpu.split(",")
    if (
        not gpu
        or len(set(devices)) != len(devices)
        or not all(re.fullmatch(r"(?:[0-9]+|GPU-[0-9a-fA-F-]+)", d) for d in devices)
    ):
        raise ValueError("Set CUDA_VISIBLE_DEVICES to assigned IDs only")
    count = int(Queue(root).info()["limits"]["max_workers"])
    procs = []
    try:
        for gpu in devices[:count]:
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
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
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
            for opt in ("model", "data"):
                a.add_argument("--" + opt, type=Path, required=True)
            a.add_argument("--max-workers", type=int, required=True)
            a.add_argument("--gpu-hours", type=float, required=True)
            a.add_argument("--deadline", type=float, help="Unix UTC seconds")
            a.add_argument("--scope", choices=("pilot", "full"), default="full")
            a.add_argument("--no-reserve", action="store_true")
            a.add_argument(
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
