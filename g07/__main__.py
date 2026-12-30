"""Single-node G07 runner. The persistent output contains counts, never model text."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import monotonic
import json
import os
import sys
import traceback
import hashlib

from .episode import evaluate, require, validate
from .design import BLOCKS, FAMILIES, keys, route, sequence
from .wire import ROOT, version, render, decode


def write_once(file, text):
    # A partial write cannot masquerade as a finished cell.
    tmp = file.with_suffix(file.suffix + ".part")
    with tmp.open("x") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp, file)
    tmp.unlink()


def pack(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def save(out, key, row):
    validate(row, tuple(key))
    data = pack([version_id(out), key, row])
    write_once(
        out / "cells" / ("-".join(map(str, key)) + ".json"),
        pack([data, hashlib.sha256(data.encode()).hexdigest()]),
    )


def version_id(out):
    return (out / "VERSION").read_text().strip()


def load(out):
    require(version_id(out) == version(), "revision mismatch")
    rows = {}
    for file in (out / "cells").iterdir():
        require(
            file.is_file() and not file.is_symlink() and file.suffix == ".json",
            "unclosed cell",
        )
        data, digest = json.loads(file.read_text())
        require(hashlib.sha256(data.encode()).hexdigest() == digest, "corrupt cell")
        tag, key, row = json.loads(data)
        require(
            tag == version_id(out) and file.name == "-".join(map(str, key)) + ".json",
            "identity",
        )
        validate(row, tuple(key))
        k = tuple(key)
        require(k not in rows, "duplicate")
        rows[k] = row
    return rows


def finish(out, *, draft=False):
    rows = load(out)
    costs = json.loads((out / "SECONDS").read_text())
    elapsed = None
    if not draft:
        cost = json.loads((out / "RUN").read_text())
        elapsed = cost["seconds"]
        require(
            type(elapsed) is int
            and cost["process_milli_gpuh"] == round(elapsed * 8000 / 3600),
            "run charge",
        )
    report = render(rows, costs, elapsed)
    decode(report)
    return report


def pipeline(out, engine):
    # Always recompute the next stage from the complete first panel.
    stage, rows, costs = "pilot", {}, {}
    while stage in BLOCKS:
        start = monotonic()
        with ThreadPoolExecutor(max_workers=8) as pool:
            jobs = {pool.submit(evaluate, engine, key): key for key in keys(stage)}
            try:
                for done in as_completed(jobs):
                    key = jobs[done]
                    row = done.result()
                    save(out, key, row)
                    rows[key] = row
            except BaseException:
                for job in jobs:
                    job.cancel()
                raise
        require(load(out) == rows, "saved results differ")
        costs[stage] = round(monotonic() - start)
        nxt = route(rows, stage)
        print("G07_STEP", stage, len(jobs), costs[stage], nxt, flush=True)
        stage = nxt
    require(sequence(rows)[1] == stage, "route disagreement")
    write_once(out / "SECONDS", pack(costs))
    return finish(out, draft=True)


def run(out):
    from importlib.metadata import version as package
    from scripts import models
    from vs.model import Engine
    import torch, re

    start = monotonic()
    require(
        sys.version_info[:2] == (3, 11) and not sys.flags.optimize,
        "requires Python 3.11",
    )
    require(
        all(os.getenv(k) == "1" for k in ("TRANSFORMERS_OFFLINE", "HF_HUB_OFFLINE")),
        "offline required",
    )
    require(
        package("sglang") == "0.5.12"
        and package("transformers") == "5.6.0"
        and package("torch").split("+")[0] == "2.11.0",
        "incompatible backend",
    )
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(8))))
    devices = [s.strip() for s in visible.split(",")]
    require(
        len(set(devices)) == len(devices) == torch.cuda.device_count() == 8,
        "requires eight GPUs",
    )
    root = Path(os.environ["MODELS"]).resolve(strict=True)
    model = root / "Qwen3.5-4B"
    require(
        not out.is_relative_to(root) and not out.is_relative_to(ROOT),
        "use a new output path",
    )
    require(re.fullmatch(r"g07-[A-Za-z0-9_-]{6,80}", out.name), "bad output name")
    out.mkdir(mode=0o700)
    (out / "cells").mkdir()
    write_once(out / "VERSION", version())
    try:
        spec = json.loads((ROOT / "scripts/models.lock.json").read_text())[
            models.PRIMARY
        ]
        models.stage(models.PRIMARY, spec, model, False)
        with Engine(model, seed=11, devices=devices) as engine:
            require({248044, 248046} <= engine._stop, "unexpected tokenizer stops")
            engine.smoke()
            from .world import advice
            from vs.rollout import HUB

            for f in FAMILIES:
                require(
                    len(
                        {
                            len(engine.tokenizer.encode(HUB + "\n\n" + advice(f, h)))
                            for h in "MR"
                        }
                    )
                    == 1,
                    "length mismatch",
                )
            pipeline(out, engine)
            engine.smoke()
        require(version_id(out) == version(), "modified code")
        elapsed = round(monotonic() - start)
        write_once(
            out / "RUN",
            pack(
                dict(seconds=elapsed, process_milli_gpuh=round(elapsed * 8000 / 3600))
            ),
        )
        report = finish(out)
        write_once(out / "G07_REPORT.txt", report)
        print(report, end="", flush=True)
    except BaseException as exc:
        frames = traceback.extract_tb(exc.__traceback__)
        locations = [
            Path(x.filename).name + "+" + str(x.lineno)
            for x in frames
            if Path(x.filename).is_relative_to(ROOT)
        ]
        msg = "G07_HALT " + type(exc).__name__ + " " + ",".join(locations[-5:])
        found = re.fullmatch(
            r"SGLang 端口 [0-9]+ 提前退出，退出码 (-?[0-9]+)", str(exc)
        )
        if found:
            msg += " backend_exit=" + found[1]
        write_once(out / "HALT.txt", msg + "\n")
        print(msg, flush=True)
        raise


def main():
    os.umask(0o077)
    require(len(sys.argv) == 2, "one command")
    cmd = sys.argv[1]
    if cmd == "plan":
        print("G07_PLAN", version(), len(FAMILIES), {s: len(keys(s)) for s in BLOCKS})
    elif cmd == "check":
        rows, costs = decode(sys.stdin.read(64001))
        print(
            "G07_VERIFIED",
            version(),
            len(rows),
            sequence(rows)[1],
            sum(c["input"] + c["output"] for c in costs.values()),
        )
    elif cmd in ("run", "report"):
        out = Path(os.environ["G07_OUT"]).resolve()
        if cmd == "run":
            run(out)
        else:
            require(not (out / "HALT.txt").exists(), "halted")
            report = (out / "G07_REPORT.txt").read_text()
            require(report == finish(out), "report mismatch")
            print(report, end="")
    else:
        raise ValueError("unknown command")


if __name__ == "__main__":
    main()
