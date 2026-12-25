"""G03 runs one prefix with both Worker sizes per claim, on a shared POSIX volume."""

from __future__ import annotations

from itertools import product
import os
import random
import time

import queue_g02 as files
from sources_g02 import check

SIZES = ("4", "9")
PROMPTS = ("A", "B")


def grid(rows, extra=False):
    names = sorted(k for k, r in rows.items() if not extra or r.split == "P")
    return list(product(names, range(18, 24) if extra else (16, 17), PROMPTS, SIZES))


def describe(rows):
    primary, extra = grid(rows), grid(rows, True)
    return dict(
        tasks=len(rows),
        families=len({r.family for r in rows.values()}),
        base_roots=len(primary) // 4,
        base_prefixes=len(primary),
        base_slots=2 * len(primary),
        extra_prefixes=len(extra),
        max_slots=2 * (len(primary) + len(extra)),
        devices_per_model=4,
    )


def tag(job):
    task, i, prompt, router = job
    return f"{task}_{i}_{prompt}{router}"


def path(root, job):
    return root / "blocks" / (tag(job) + ".json")


def signal(base, rows):
    """Exploratory allocation only. Both signs count and no family is selected for follow-up."""
    tasks = [k for k, row in rows.items() if row.split == "P"]
    check(
        len(tasks) == len({rows[t].family for t in tasks}),
        "P expansion requires exactly one task per family",
    )
    seen = []
    # Each comparison changes one role. Each pair of roots needs observable, clean handoffs.
    for prompt, role, fixed in product(PROMPTS, ("router", "worker"), SIZES):
        for metric in ("B", "pre_B") if role == "router" else ("WB",):
            counts = {sign: [set(), set()] for sign in (-1, 1)}
            for task in tasks:
                deltas = []
                for i in (16, 17):

                    def lookup(size):
                        r, w = (size, fixed) if role == "router" else (fixed, size)
                        return base[task, i, prompt, r]["arms"][w]

                    a, b = lookup("4"), lookup("9")
                    if all(
                        x["handoff"] and not (x["bad"] or x["limit"] or x["generation_truncated"])
                        for x in (a, b)
                    ):
                        deltas.append(b[metric] - a[metric])
                if len(deltas) == 2 and sum(deltas):
                    sign = 1 if sum(deltas) > 0 else -1
                    n, unstable = counts[sign]
                    n.add(rows[task].family)
                    if deltas[0] != deltas[1]:
                        unstable.add(rows[task].family)
            for sign, (families, unstable) in counts.items():
                if len(families) >= 2 and unstable:
                    seen.append(
                        dict(
                            prompt=prompt,
                            changed_role=role,
                            fixed_size=fixed,
                            metric=metric,
                            sign=sign,
                            families=len(families),
                            inconsistent=len(unstable),
                        )
                    )
    return dict(expand=bool(seen), triggers=seen)


def decision(root, rows):
    marker = root / "expansion.json"
    if marker.exists():
        return files.read(marker)
    keys = [j for j in grid(rows) if rows[j[0]].split == "P"]
    if not all(path(root, j).exists() for j in keys):
        return None
    report = signal({j: files.read(path(root, j)) for j in keys}, rows)
    try:
        files.write_once(marker, report)
    except FileExistsError:
        check(files.read(marker) == report, "inconsistent expansion decision")
    return report


def available(root, rows):
    if (root / "PAUSE").exists() or (root / "return.zip").exists():
        return []
    claimed = set(os.listdir(root / "claims"))
    ready = [j for j in grid(rows) if tag(j) not in claimed]
    random.SystemRandom().shuffle(ready)
    # Give the P panel priority so the expansion decision is ready before the T tail.
    ready.sort(key=lambda j: rows[j[0]].split != "P")
    if ready:
        return ready
    outcome = decision(root, rows)
    if outcome and outcome["expand"]:
        ready = [j for j in grid(rows, True) if tag(j) not in claimed]
        random.SystemRandom().shuffle(ready)
    return ready


def claim(root, rows, owner):
    while True:
        jobs = available(root, rows)
        if not jobs:
            return None
        for job in jobs:
            if (root / "PAUSE").exists():
                return None
            folder = root / "claims" / tag(job)
            try:
                folder.mkdir(mode=0o700)
            except FileExistsError:
                continue
            check(not path(root, job).exists(), "unowned block")
            files.write_once(folder / "owner.json", dict(job=tag(job), owner=owner, time=time.time()))
            return job


def recover(root, rows, batch):
    """Requires exclusive lock and stopped nodes. Archive all dependent extras before a P retry."""
    check(not (root / "return.zip").exists(), "batch already sealed")
    jobs = {tag(j): j for j in grid(rows) + grid(rows, True)}
    claims = set(os.listdir(root / "claims"))
    check(claims <= jobs.keys(), "unexpected claim")
    check(all(p.stem in claims for p in (root / "blocks").glob("*.json")), "unowned block")
    invalid = set()
    for name in claims:
        dest = path(root, jobs[name])
        if not dest.exists():
            invalid.add(name)
            continue
        result = files.read(dest)
        owner = files.read(root / "claims" / name / "owner.json")["owner"]
        check(result["owner"] == owner and result["batch"] == batch, "foreign block")
        receipt = root / "receipts" / (owner + ".json")
        if not receipt.exists() or not files.read(receipt)["verified"]:
            invalid.add(name)
        else:
            rec = files.read(receipt)
            check(rec["batch"] == batch and name in rec["completed"], "missing completion record")
    invalidate_gate = any(jobs[n][1] < 18 and rows[jobs[n][0]].split == "P" for n in invalid)
    dependent = {n for n in claims - invalid if jobs[n][1] >= 18 and invalidate_gate}
    if invalid:
        folder = root / "retired" / str(time.time_ns())
        folder.mkdir()
        marker = root / "expansion.json"
        if invalidate_gate and marker.exists():
            marker.rename(folder / marker.name)
        # Move main P blocks last. Even an interrupted recovery will see the old P claim.
        for name in sorted(invalid | dependent, key=lambda k: -jobs[k][1]):
            sub = folder / ("dependent" if name in dependent else "unverified")
            sub.mkdir(exist_ok=True)
            f = path(root, jobs[name])
            if f.exists():
                f.rename(sub / f.name)
            (root / "claims" / name).rename(sub / name)
    return dict(unverified=len(invalid), dependent=len(dependent), gate_invalidated=invalidate_gate)
