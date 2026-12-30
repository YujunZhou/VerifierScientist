"""Single-writer files. No lease expiry, no duplicate inference after lost nodes."""

from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from hashlib import sha256
from pathlib import Path
from time import time, sleep, monotonic
import json, os, tempfile
from g07.episode import require
from . import design as d

ROOT = Path(__file__).resolve().parents[1]
WINDOW = 36000
WATCH = 39000


def text(obj):
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    )


def digest(x):
    return sha256(text(x).encode()).hexdigest()


def version():
    return sha256((ROOT / "parallel7/SHA256SUMS").read_bytes()).hexdigest()[:16]


def put(path, obj, *, optional=False):
    raw = text([digest(obj), obj])
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".p7-", delete=False, mode="w"
    ) as f:
        tmp = Path(f.name)
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, path)
    except FileExistsError:
        if optional:
            return False
        raise
    finally:
        tmp.unlink(missing_ok=True)
    return True


def read(path):
    require(path.is_file() and not path.is_symlink(), "missing record")
    h, obj = json.loads(path.read_text())
    require(h == digest(obj), "bad record")
    return obj


def start(root, side, nodes, source_fp):
    require(1 <= nodes <= 25 and type(side) is bool, "allocation")
    root.mkdir(mode=0o700)
    meta = dict(
        nodes=nodes,
        side=side,
        version=version(),
        source=source_fp,
        job=os.urandom(16).hex(),
    )
    for name in ("started", "closed", "ready"):
        (root / name).mkdir()
    put(root / "config", meta)
    advance(root, meta, [], {})
    return meta


def stamp(meta, stage, groups):
    return digest([meta, stage, groups])


def advance(root, meta, history, rows):
    i = 0 if not history else d.STAGES.index(history[-1]["stage"]) + 1
    for stage in d.STAGES[i:]:
        todo = d.plan(stage, rows, meta["side"])
        if todo:
            break
    else:
        put(root / "end", dict(count=len(history), reason="exhausted"))
        return
    eta = 0
    if history:
        elapsed = max(0, time() - read(root / "start"))
        # Estimate relative work from observed decoding volume for each pair and
        # environment. Calibrate tokens to seconds using measured wall time only.
        weight = {}
        for k, r in rows.items():
            group = (k[0], k[1])
            amount, n = weight.get(group, (0, 0))
            weight[group] = (amount + max(1, r["output"] + r["input"] / 20), n + 1)

        def estimate(k):
            if (k[0], k[1]) in weight:
                x, n = weight[k[0], k[1]]
                return x / n
            x, n = weight["base", k[1]]
            return x / n * (2 if k[0] in ("long", "science") else 1)

        volume = sum(x for x, n in weight.values())
        eta = round(
            sum(h["seconds"] for h in history)
            * sum(map(estimate, todo))
            / max(volume, 1)
        )
        if elapsed >= WINDOW or elapsed + eta > WINDOW * 1.05:
            put(
                root / "end",
                dict(count=len(history), reason="window", next=stage, eta=eta),
            )
            return
    groups = d.packs(stage, todo)
    directory = root / str(len(history))
    directory.mkdir()
    for s in ("claim", "done"):
        (directory / s).mkdir()
    feed = {k[1]: None for k in todo if k[0] == "science"}
    for pair in feed:
        feed[pair] = [[list(k), s] for k, s in d.source(rows, pair).items()]
    put(
        directory / "plan",
        dict(
            stage=stage,
            groups=groups,
            stamp=stamp(meta, stage, groups),
            feedback=feed,
            eta=eta,
        ),
    )


def sealed(root, meta, index, rows):
    directory = root / str(index)
    spec = read(directory / "plan")
    stage = spec["stage"]
    expected = d.packs(stage, d.plan(stage, rows, meta["side"]))
    token = stamp(meta, stage, expected)
    require(
        token == spec["stamp"] and stamp(meta, stage, spec["groups"]) == token,
        "wrong plan",
    )
    science = {k[1] for b in expected for k in b if k[0] == "science"}
    require(
        spec["feedback"]
        == {p: [[list(k), x] for k, x in d.source(rows, p).items()] for p in science},
        "wrong source",
    )
    ids = {str(i) for i in range(len(expected))}
    for name in ("claim", "done"):
        require(
            {f.name for f in (directory / name).iterdir() if not f.name.startswith(".")}
            == ids,
            "incomplete",
        )
    before = len(rows)
    owners = set()
    for i, group in enumerate(expected):
        owner = read(directory / "claim" / str(i))
        require(type(owner) is int and 0 <= owner < meta["nodes"], "owner")
        owners.add(owner)
        mark, block, who, values = read(directory / "done" / str(i))
        require(
            (mark, block, who, len(values)) == (token, i, owner, len(group)),
            "block identity",
        )
        for k, r in zip(group, values, strict=True):
            d.validate_row(k, r)
            require(k not in rows, "duplicate")
            rows[k] = r
    return dict(
        stage=stage,
        n=len(rows) - before,
        seconds=read(directory / "seconds"),
        owners=sorted(owners),
    )


def work(root, meta, index, node, models, run=d.execute):
    folder = root / str(index)
    spec = read(folder / "plan")
    groups = spec["groups"]
    token = spec["stamp"]
    require(stamp(meta, spec["stage"], groups) == token, "invalid grouping")
    feedback = {p: {tuple(k): v for k, v in kv} for p, kv in spec["feedback"].items()}
    put(folder / "opened", time(), optional=True)
    cursor = node * len(groups) // meta["nodes"]
    queue = iter((cursor + i) % len(groups) for i in range(len(groups)))
    count = 0
    deadline = read(root / "start") + WATCH
    last = monotonic()
    with ThreadPoolExecutor(max_workers=16) as pool:
        pending = {}
        parcels = {}
        try:
            while True:
                while len(pending) < 16 and not (root / "halt").exists():
                    if time() >= deadline:
                        put(root / "halt", [index, node, "overrun"], optional=True)
                        break
                    for i in queue:
                        path = folder / "claim" / str(i)
                        if not path.exists() and put(path, node, optional=True):
                            break
                    else:
                        break
                    parcels[i] = []
                    for k in groups[i]:
                        f = pool.submit(run, models, tuple(k), feedback)
                        parcels[i].append(f)
                        pending[f] = i
                if not pending:
                    break
                done = wait(pending, timeout=30, return_when=FIRST_COMPLETED).done
                if done:
                    last = monotonic()
                if time() >= deadline or monotonic() - last > 2400:
                    put(root / "halt", [index, node, "timeout"], optional=True)
                for f in done:
                    i = pending.pop(f)
                    f.result()
                    if all(task not in pending for task in parcels[i]):
                        values = [a.result() for a in parcels.pop(i)]
                        put(folder / "done" / str(i), [token, i, node, values])
                        count += len(values)
        except BaseException:
            put(root / "halt", [index, node, "worker"], optional=True)
            for f in pending:
                f.cancel()
            raise
    return count


def promote(root, meta, i):
    folder = root / str(i)
    put(folder / "seconds", max(1, round(time() - read(folder / "opened"))))
    history, rows = [], {}
    if i:
        history, kv = read(root / str(i - 1) / "snapshot")
        rows = {tuple(k): v for k, v in kv}
    history.append(sealed(root, meta, i, rows))
    put(folder / "snapshot", [history, list(rows.items())])
    advance(root, meta, history, rows)
    return history[-1]


def cycle(root, meta, node, models, run=d.execute, poll=8):
    i = 0
    total = 0
    observed = monotonic()
    deadline = read(root / "start") + WATCH
    while not (root / "halt").exists() and not (root / "end").exists():
        folder = root / str(i)
        if time() >= deadline or monotonic() - observed > 2400:
            put(
                root / "halt",
                [i, node, "overrun" if time() >= deadline else "plan_stalled"],
                optional=True,
            )
            break
        if not (folder / "plan").exists():
            sleep(poll)
            continue
        observed = monotonic()
        if (folder / "snapshot").exists():
            i += 1
            continue
        tasks = len(read(folder / "plan")["groups"])
        total += work(root, meta, i, node, models, run)
        last = -1
        changed = monotonic()
        while not (root / "end").exists() and not (root / "halt").exists():
            if (root / str(i + 1) / "plan").exists():
                break
            n = sum(f.name.isdigit() for f in (folder / "done").iterdir())
            if n != last:
                last, changed = n, monotonic()
            if time() >= deadline or monotonic() - changed > 2400:
                put(root / "halt", [i, node, "idle"], optional=True)
                break
            if (
                n == tasks
                and not (folder / "advance").exists()
                and put(folder / "advance", node, optional=True)
            ):
                info = promote(root, meta, i)
                print(
                    "P7_STEP", i, info["stage"], info["n"], info["seconds"], flush=True
                )
                break
            sleep(poll)
        observed = monotonic()
        i += 1
    return total


def materialize(root, meta, count):
    history, rows = [], {}
    pos = 0
    for i in range(count):
        spec = read(root / str(i) / "plan")
        while pos < len(d.STAGES) and d.STAGES[pos] != spec["stage"]:
            require(not d.plan(d.STAGES[pos], rows, meta["side"]), "skipped wave")
            pos += 1
        require(pos < len(d.STAGES), "bad stage order")
        history.append(sealed(root, meta, i, rows))
        pos += 1
    return history, rows, pos


def get_meta(root):
    meta = read(root / "config")
    require(meta["version"] == version(), "revision changed")
    return meta


def records(root, meta):
    started = {int(x.name) for x in (root / "started").iterdir() if x.name.isdigit()}
    closed = {int(x.name) for x in (root / "closed").iterdir() if x.name.isdigit()}
    require(started == closed and started, "missing node receipt")
    limits = set(range(meta["nodes"]))
    require(started <= limits, "unregistered node")
    receipts = {j: read(root / "closed" / str(j)) for j in sorted(started)}
    for j, a in receipts.items():
        require(a["job"] == meta["job"] and a["node"] == j, "node mismatch")
    return receipts
