"""Read-only cross-check of the single reported full G07 batch. No inference."""

import json
import math
import os
import re
import stat
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

from g07.episode import require
from parallel7 import design as d
from parallel7 import fleet as q
from parallel7 import report

LOCAL = "fb81e283e3fc82bb8a5bdac945bdd116830925ee5bb72e1c43522c7b8a08dc69"
REPORTED = "27f1650b7df5144b"
SOURCE = "d94f9d0dd1b938ccda7e88c0fb532e811c3690116629aa1c88106d3cda64bc14"
SIZES = (1152, 4480, 4160, 986, 1536, 1536, 1536, 1536, 5120, 1536, 5120)
TOTAL = 28698
MANIFEST = "parallel7/SHA256SUMS"


def line(*parts):
    return " ".join(map(str, parts))


def bounded(path, limit):
    """Only regular files in a stationary, non-symlink tree."""
    require(path.resolve(strict=True) == path, "alias")
    with os.fdopen(
        os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
    ) as f:
        info = os.fstat(f.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "link")
        require(info.st_size <= limit, "size")
        raw = f.read(limit + 1)
        require(len(raw) == info.st_size, "changed")
        return raw


class Archive(type(Path())):
    """Keep fleet.read's checksum check, also reject noncanonical records."""

    def read_text(self, *args, **kwargs):
        raw = bounded(self, 2_000_000).decode("ascii")
        record = json.loads(raw)
        require(isinstance(record, list) and raw == q.text(record), "encoding")
        if self.parent.name == "done":
            _, i, node, values = record[1]
            require(type(i) is type(node) is int and type(values) is list, "block")
        return raw


def paths(env):
    root = Archive(env["P7_OUT"])
    require(re.fullmatch(r"p7-[a-zA-Z0-9_-]{6,80}", root.name), "output")
    code = Path(env["P7_CODE"]) if env.get("P7_CODE") else None
    reserved = [q.ROOT]
    for name in ("G08_OUT", "MODELS"):
        if env.get(name):
            reserved.append(Path(env[name]).resolve())
    for path in (root, code):
        if path is None:
            continue
        require(path.is_absolute() and path.is_dir() and path.resolve() == path, "path")
        for other in reserved:
            require(
                not (path.is_relative_to(other) or other.is_relative_to(path)),
                "overlap",
            )
        reserved.append(path)
    return root, code


def manifest(folder, expected, allowed=None):
    raw = bounded(folder / MANIFEST, 65_536)
    digest = sha256(raw).hexdigest()
    require(
        digest == LOCAL
        if expected == LOCAL[:16]
        else digest[:16] == REPORTED == expected,
        "manifest",
    )
    items = {}
    for entry in raw.decode("ascii").splitlines():
        checksum, name = entry.split("  ")
        require(name not in items and (allowed is None or name in allowed), "scope")
        require(
            sha256(bounded(folder / name, 2_000_000)).hexdigest() == checksum, "code"
        )
        items[name] = checksum
    return items


def category(name):
    if "/test_" in name or name.endswith("SHA256SUMS"):
        return "test_manifest"
    if name.endswith(("fleet.py", "__main__.py", "run.sh")):
        return "schedule"
    if name.endswith("design.py"):
        return "plan"
    if name.endswith(
        ("world.py", "episode.py", "treat.py", "native.py", "scientist.py")
    ):
        return "prompt_score"
    if name.endswith(("wire.py", "report.py", "harness.py")):
        return "score_report"
    return "runtime_source"


def compare(code, version):
    local = manifest(q.ROOT, LOCAL[:16])
    if code is None:
        return ["CODE absent diff_unknown"]
    prior = manifest(code, version, local)
    changed = sorted(k for k, v in local.items() if prior.get(k) != v)
    return [line("CODE", "checked", len(changed))] + [
        line("DIFF", category(k), k, "changed" if k in prior else "absent")
        for k in changed
    ]


def directory(folder):
    require(folder.is_dir() and not folder.is_symlink(), "directory")
    return {x.name for x in folder.iterdir()}


def integer(x, high=TOTAL):
    return type(x) is int and 0 <= x <= high


def timestamp(x):
    return type(x) in (float, int) and math.isfinite(x) and 0 < x < 10**11


def metadata(root):
    names = directory(root)
    require(
        "halt" not in names
        and {x for x in names if x.isdigit()} == {str(i) for i in range(len(SIZES))},
        "unfinished",
    )
    require(
        q.text(q.read(root / "end"))
        == q.text({"count": len(SIZES), "reason": "exhausted"}),
        "end",
    )
    meta = q.read(root / "config")
    require(
        set(meta) == {"job", "nodes", "side", "source", "version"}
        and meta["version"] in (LOCAL[:16], REPORTED)
        and meta["side"] is False
        and meta["source"] == SOURCE
        and integer(meta["nodes"], 25)
        and meta["nodes"]
        and re.fullmatch("[a-f0-9]{32}", meta["job"]),
        "metadata",
    )
    return meta


def receipts(root, meta):
    begin = q.read(root / "start")
    require(timestamp(begin), "start")
    registered = {str(i) for i in range(meta["nodes"])}
    started, closed, ready = (
        directory(root / x) for x in ("started", "closed", "ready")
    )
    require(ready and ready <= started == closed <= registered, "registration")
    nodes = q.records(root, meta)
    for j, item in nodes.items():
        require(
            set(item)
            == {"node", "job", "start", "end", "seconds", "phase", "status", "n"}
            and type(item["node"]) is int
            and integer(item["n"])
            and timestamp(item["start"])
            and timestamp(item["end"])
            and item["end"] >= item["start"]
            and integer(item["seconds"], 10**7)
            and item["seconds"] == max(0, round(item["end"] - item["start"])),
            "receipt",
        )
        require(
            q.text(q.read(root / "started" / str(j)))
            == q.text([meta["job"], j, item["start"]]),
            "launch",
        )
        if str(j) in ready:
            require(
                (item["status"], item["phase"]) == ("ok", "exit")
                and q.text(q.read(root / "ready" / str(j))) == "1",
                "ready",
            )
        else:
            require(
                (item["status"], item["phase"], item["n"]) == ("failed", "setup", 0),
                "failure",
            )
    require(begin in [r["start"] for r in nodes.values()], "first launch")
    elapsed = round(max(r["end"] for r in nodes.values()) - begin)
    require(elapsed >= 0, "duration")
    return nodes, elapsed


def sealed(root, meta, nodes):
    expected = Counter()
    for i, (stage, size) in enumerate(zip(d.STAGES, SIZES, strict=True)):
        folder = root / str(i)
        require(
            directory(folder)
            == {"plan", "opened", "claim", "done", "advance", "seconds", "snapshot"},
            "stage",
        )
        spec = q.read(folder / "plan")
        require(
            set(spec) == {"stage", "groups", "stamp", "feedback", "eta"}
            and spec["stage"] == stage
            and integer(spec["eta"], 10**7)
            and sum(map(len, spec["groups"])) == size
            and timestamp(q.read(folder / "opened")),
            "plan",
        )
        leader = q.read(folder / "advance")
        require(type(leader) is int and nodes[leader]["status"] == "ok", "promoter")
        ids = {str(j) for j in range(len(spec["groups"]))}
        for tag in ("claim", "done"):
            require(directory(folder / tag) == ids, "missing block")
        for j, group in enumerate(spec["groups"]):
            owner = q.read(folder / "claim" / str(j))
            require(type(owner) is int and nodes[owner]["status"] == "ok", "owner")
            expected[owner] += len(group)
    require(all(expected[j] == r["n"] for j, r in nodes.items()), "accounting")
    history, rows, pos = q.materialize(root, meta, len(SIZES))
    require(pos == len(d.STAGES) and len(rows) == TOTAL, "coverage")
    kinds = Counter(
        k[0] if k[0] in ("science", "native") else "controlled" for k in rows
    )
    require(
        kinds == {"controlled": 13274, "native": 15360, "science": 64}, "composition"
    )
    ordered = list(rows.items())
    stop = 0
    for i, h in enumerate(history):
        require(
            h["n"] == SIZES[i] and integer(h["seconds"], 10**7) and h["seconds"], "size"
        )
        stop += h["n"]
        snap = [history[: i + 1], ordered[:stop]]
        require(
            bounded(root / str(i) / "snapshot", 20_000_000)
            == q.text([q.digest(snap), snap]).encode(),
            "snapshot",
        )
    return history, rows


def costs(root, meta, nodes, elapsed, history, rows):
    local = report.render(meta, history, rows, nodes, "closed", "exhausted", elapsed)
    require(report.check(local) == ("closed", TOTAL), "local check")
    lines = local.splitlines()
    archived = "P7_REPORT.txt" in directory(root)
    if archived:
        raw = bounded(root / "P7_REPORT.txt", 50_000).decode("ascii")
        body, end = raw.rsplit("P7_END ", 1)
        require(end == sha256(body.encode()).hexdigest() + "\n", "report checksum")
        header, *rest = body.splitlines()
        # Compare the archived identity to its own config. Never rewrite the
        # config, the archived text or the version used by fleet/report.
        require(
            header.split()[:2] == ["P7_BEGIN", meta["version"]]
            and header.split()[2:] == lines[0].split()[2:]
            and rest == lines[1:-1],
            "report content",
        )
    active = sum(x["status"] == "ok" for x in nodes.values())
    owners = sum(bool(x["n"]) for x in nodes.values())
    return [
        line("REPORT", "matched" if archived else "absent"),
        "NODE_KEY configured started ready closed owners elapsed_s receipt_milli_gpu_h",
        line(
            "NODE",
            meta["nodes"],
            len(nodes),
            active,
            len(nodes),
            owners,
            elapsed,
            round(sum(n["seconds"] for n in nodes.values()) * 8000 / 3600),
        ),
        *[s for s in lines if s.startswith(("COST_KEY ", "COST "))],
    ]


def contrasts(wave, state, positions):
    for arm in "DM":
        diff = [a["K"]["S"] - a[arm]["S"] for _, a in positions]
        net = Counter()
        for (family, _), value in zip(positions, diff, strict=True):
            net[family] += value
        vector = [net[f] for f in d.base.FAMILIES]
        absolute = sorted(map(abs, vector), reverse=True)
        yield line(
            "PAIR",
            wave,
            state,
            "K-" + arm,
            len(diff),
            diff.count(1),
            diff.count(-1),
            sum(diff),
        )
        yield line(
            "FLOW",
            wave,
            state,
            "K-" + arm,
            absolute[0],
            sum(absolute[:3]),
            sum(absolute),
            *vector,
        )


def analysis(rows):
    data = d.original(rows, "94")
    require(d.base.sequence(data)[1] == "complete", "94 coverage")
    yield "CELL_KEY wave cj arm n S H business manual auto checked_no_business manual_events auto_events"
    yield "PAIR_KEY wave cj contrast n saved lost net"
    yield line(
        "FLOW_KEY wave cj contrast top1_abs top3_abs total_abs", *d.base.FAMILIES
    )
    yield "BEST_KEY wave arms n S K K_minus_best ties_00_01_10_11"
    for wave in (0, 1):
        pool = []
        winners = {"DR": [], "DMR": []}
        for c, j in d.base.STATES:
            state = f"{c}{j}"
            cells = [
                (f, {h: data[f, c, j, t, h] for h in d.ARMS})
                for f in d.base.FAMILIES
                for t in range(wave * 4, wave * 4 + 4)
            ]
            pool.extend(cells)
            scores = {}
            for h in d.ARMS:
                group = [a[h] for _, a in cells]
                totals = [
                    sum(bool(r[k]) for r in group)
                    for k in ("S", "H", "D", "manual", "auto")
                ]
                scores[h] = totals[0]
                yield line(
                    "CELL",
                    wave,
                    state,
                    h,
                    len(group),
                    *totals,
                    sum(r["checked"] and not r["D"] for r in group),
                    sum(r["manual"] for r in group),
                    sum(r["auto"] for r in group),
                )
            yield from contrasts(wave, state, cells)
            for arms, choices in winners.items():
                best = max(scores[h] for h in arms)
                choices.append((best, "".join(h for h in arms if scores[h] == best)))
        yield from contrasts(wave, "all", pool)
        values = [sum(a[h]["S"] for _, a in pool) for h in d.ARMS]
        for arms, choices in winners.items():
            score = sum(s for s, _ in choices)
            yield line(
                "BEST",
                wave,
                arms,
                len(pool),
                score,
                values[-1],
                values[-1] - score,
                *(ties for _, ties in choices),
            )
        expected = ([68, 70, 61, 100], [72, 85, 78, 90])[wave]
        yield line(
            "PRIOR_S", wave, "match" if values == expected else "different", *values
        )


def previous(env):
    reason = "environment"
    try:
        require(sys.version_info[:2] == (3, 11) and not sys.flags.optimize, "runtime")
        if not env.get("P7_OUT"):
            return "PREV_SKIP absent"
        reason = "paths"
        root, code = paths(env)
        reason = "metadata"
        meta = metadata(root)
        version = meta["version"]
        reason = "manifest"
        changes = compare(code, version)
        reason = "receipts"
        nodes, elapsed = receipts(root, meta)
        reason = "seal"
        history, rows = sealed(root, meta, nodes)
        reason = "report"
        cost = costs(root, meta, nodes, elapsed, history, rows)
        reason = "summary"
        status = "reported_unverified" if version == REPORTED else "local_manifest"
        lines = [
            line("PREV_BEGIN", version, status, "full exhausted 11 28698"),
            "ROWS controlled 13274 native 15360 science 64",
            *changes,
            *cost,
            "BASE 94",
            *analysis(rows),
        ]
        body = "\n".join(lines) + "\n"
        require(body.isascii() and len(body) < 16_000, "bounded")
        return body + "PREV_END " + sha256(body.encode()).hexdigest()
    except Exception:  # noqa: BLE001
        # Never echo filesystem, job id, payload, exception text or partial totals.
        return "PREV_SKIP " + reason


if __name__ == "__main__":
    print(previous(os.environ) if len(sys.argv) == 1 else "PREV_SKIP arguments")
