"""Adapter for the sealed G04.4 scheduler. Separate roots, budgets and stop conditions."""

import importlib
import math
import re
import statistics
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import prefix_probe as pp
import queue_g02 as files
import study44
import study_n
import validation
from sources_g02 import check

import schedule6 as sched

HERE = Path(__file__).resolve().parent
MODULES = {
    "native": "native6",
    "forecast": "forecast6",
    "control": "controlled6",
    "groups": "groups6",
}


def numeric(d, limit):
    check(
        type(d) is dict
        and 0 < len(d) <= limit
        and all(
            type(k) is str
            and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", k)
            and type(v) in (int, float)
            and math.isfinite(v)
            for k, v in d.items()
        ),
        "non-numeric or noncanonical summary",
    )


def render(lines, key, rows, fn, limit):
    fields = None
    for name in sorted(rows):
        x = fn(rows[name])
        numeric(x, limit)
        if fields is None:
            fields = sorted(x)
            lines.append(key + "_KEY " + " ".join(fields))
        check(set(x) == set(fields), "unbalanced fields")
        values = " ".join(str(round(x[k], 7)) for k in fields)
        lines.append(f"{key} {name} {values}")


def sensitivity(families, fn):
    """P only. One task per family. Keep the four observations separate for deletion checks."""
    rows = []
    for tasks in families.values():
        check(len(tasks) == 1, "one P task per family")
        rows.append(fn(next(iter(tasks.values()))))
    n = len(rows)
    check(n == 4 and all(set(r) == set(rows[0]) for r in rows), "fixed P panel")
    out = {"families": n}
    for key in sorted(rows[0]):
        xs = [r[key] for r in rows]
        out[key + "_pos"] = sum(x > 1e-10 for x in xs)
        out[key + "_neg"] = sum(x < -1e-10 for x in xs)
        out[key + "_lo"] = (math.fsum(xs) - max(xs)) / (n - 1)
        out[key + "_hi"] = (math.fsum(xs) - min(xs)) / (n - 1)
    return out


class Study:
    DESIGN = ("screen",)

    def __init__(self, track, nodes, hours, module=None):
        self.track, self.nodes = track, nodes
        self.FORMAT = "G06." + track
        check(type(hours) is int and 4 <= hours <= 24, "target")
        self.seconds = hours * 3600
        self.BARRIER_SECONDS = self.seconds + 3600
        self.module = module or importlib.import_module(MODULES[track])

    def inventory(self, phase):
        keys, v, rows, _ = study_n.inventory("screen")
        study44.verify_manifest(HERE)
        mode, n, aliases = sched.detail(self.track, phase, self.nodes)
        sides = ("A4", "A9")
        if self.track == "groups":
            import sources_g02

            raw = sources_g02.plan(v)
            rows = {a: raw[a] for a in aliases}
            check(
                len(rows) == 32 and all(r.split == "T" for r in rows.values()),
                "business only",
            )
            sides = ("A4",) if mode in ("screen", "fresh") else ("A9",)
        elif self.track == "control":
            rows = {}  # no benchmark task or label requested for synthetic simulation
        else:
            rows = {a: rows[a] for a in aliases}
            check(all(r.split == "P" for r in rows.values()), "P only")
        jobs = {
            f"{s}_{a}_{i}": (s, a, i, mode)
            for i in (range(10000, 10000 + n) if self.track == "control" else range(n))
            for a in aliases
            for s in sides
        }
        keys.update(
            format=self.FORMAT,
            scope=phase,
            grid=files.digest(jobs),
            night_pack=keys["pack"],
            pack=sha256((HERE / "SHA256SUMS").read_bytes()).hexdigest(),
            track=self.track,
            target=self.seconds,
            fleet_size=self.nodes,
            structure=dict(
                blocks=len(jobs),
                units=n,
                devices={"4": 6, "9": 2},
                mode=mode,
                aliases=list(aliases),
                families={a: rows[a].family if rows else a for a in aliases},
            ),
        )
        return keys, v, rows, jobs

    def execute(self, v, meters, rows, job):
        data = self.module.execute(v, meters, rows, job)
        numeric(data, 3000)
        return data

    def check_block(self, b, p, rows, name, job):
        side, alias, i, mode = job
        check(
            set(b) == {"name", "batch", "owner", "cost", "usage", "seconds", "data"}
            and p["format"] == self.FORMAT
            and p["track"] == self.track
            and p["nodes"] == self.nodes
            and p["target"] == self.seconds
            and sched.stage(p["scope"]) == mode
            and name == b["name"] == f"{side}_{alias}_{i}"
            and b["batch"] == p["batch"]
            and validation.number(b["seconds"])
            and set(b["cost"]) == {"4", "9"},
            "block identity",
        )
        if self.track == "control":
            check(not rows and alias[0] == "S", "synthetic only")
        else:
            check(
                rows[alias].split == ("T" if self.track == "groups" else "P")
                and rows[alias].alias == alias,
                "scope",
            )
        for u in b["cost"].values():
            validation.usage(u)
        check(
            b["usage"] == pp.totals(b["cost"].values()) and b["usage"]["requests"] > 0,
            "billing",
        )
        numeric(b["data"], 3000)
        self.module.validate(b["data"], job)

    def route(self, history):
        return sched.route(self.track, history, self.seconds)

    @staticmethod
    def flatten(jobs, data):
        return [(jobs[k], data[k]) for k in sorted(jobs)]

    def phase_evidence(self, base, plan, meta, records):
        receipts = [files.read(f) for f in sorted((base / "receipts").glob("*.json"))]
        origin = files.read(base.parent / "SESSION.json")["plan"]["created"]
        check(
            len(receipts) == meta["attempts"] > 0
            and len(records) == plan["structure"]["blocks"]
            and all(
                r["seconds"] >= 0 and abs(r["gpu_hours"] - 8 * r["seconds"] / 3600) < 1e-6
                for r in receipts
            ),
            "receipt clock",
        )
        first = {}
        for f in (base / "claims").glob("*/owner.json"):
            c = files.read(f)
            first[c["owner"]] = min(c["start"], first.get(c["owner"], float("inf")))
        setup = [max(0, first[r["owner"]] - r["start"]) for r in receipts if r["owner"] in first]
        start = plan["created"]
        end = max(r["start"] + r["seconds"] for r in receipts)
        check(setup and end >= start - 60 and start >= origin - 60, "clock skew")
        duration = max(1, round(end - start))
        return dict(
            sched.opportunities(self.track, self.module, records, plan["structure"]["families"]),
            track=self.track,
            blocks=len(records),
            duration=duration,
            elapsed=max(duration, round(end - origin)),
            nodes=self.nodes,
            active=len(receipts),
            setup=min(duration - 1, round(statistics.median(setup))),
            work=len(records) * sched.weight(self.track, plan["structure"]["mode"]),
        )

    def make(self, phase, plan, meta, records, jobs, data, evidence, nxt, why, prior=()):
        check(not prior and len(data) == len(jobs) == len(records), "no mixing")
        cost = meta["all_recorded_tokens"]
        lines = [
            f"G06_BEGIN {self.track} {phase}",
            "COST roots active seconds elapsed process_gpuh calls prompt generated",
            f"TOTAL {len(records)} {evidence['active']} {evidence['duration']} {evidence['elapsed']} "
            f"{meta['recorded_process_gpu_hours']:.3f} {cost['requests']} "
            f"{cost['prompt_tokens']} {cost['generated_tokens']}",
        ]
        cells = defaultdict(list)
        tasks = defaultdict(list)
        for (side, alias, _, _), d in records:
            cells[side + "_" + alias[:2]].append(d)
            tasks[side + "_" + alias + "_" + plan["structure"]["families"][alias]].append(d)
        render(lines, "BRIEF", cells, self.module.brief, 80)
        if hasattr(self.module, "accept"):
            render(lines, "ACCEPT", cells, self.module.accept, 80)
        if hasattr(self.module, "macro") or hasattr(self.module, "contrasts"):
            groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
            for (side, alias, _, _), d in records:
                family = plan["structure"]["families"][alias]
                groups[side + "_" + alias[:2]][family][alias].append(d)
            if hasattr(self.module, "macro"):
                render(lines, "MACRO", groups, self.module.macro, 50)
            else:
                render(lines, "SENS", groups, lambda panel: sensitivity(panel, self.module.contrasts), 50)
        lines.append(
            f"ROUTE {nxt} {why} signals {evidence['signals']} families {evidence['families']} "
            f"strong {evidence['strong']} families {evidence['strong_families']}"
        )
        lines.append(f"G06_END {self.track} {phase}")
        # Retain per-task denominators & paired summaries locally for independent readback.
        render(lines, "DETAIL", tasks, self.module.summary, 300)
        return "\n".join(lines)
