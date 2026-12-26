"""固定抽样格。只领取未完成的 G04 任务。一个模块出错，已领取的工作仍能独立落盘。"""

import os
import random
import re
import time

import queue_g02 as files
from sources_g02 import check

import judge04


def grid(rows):
    jobs = {}
    for alias, row in sorted(rows.items()):
        check(
            row.alias == alias
            and row.domain in ("daily_life", "finance")
            and row.split in ("P", "T")
            and re.fullmatch(row.split + row.domain[0].upper() + r"[0-9]+", alias),
            "unexpected task",
        )
        for i in range(24, 30 if row.split == "P" else 26):
            for side in ("A4", "B4", "A9"):
                if side == "A9" and i >= 26:
                    continue
                jobs[f"{side}_{alias}_{i}"] = (side, alias, i)
    cases = judge04.jobs()
    check(len(set(cases)) == len(cases) == 32, "unexpected C inventory")
    for name in cases:
        check(re.fullmatch("[a-zA-Z0-9_]+", name), "case identifier")
        for side in ("C4", "C9"):
            jobs[f"{side}_{name}"] = (side, name, None)
    return jobs


def summary(jobs):
    counts = {k: sum(x[0] == k for x in jobs.values()) for k in ("A4", "A9", "B4", "C4", "C9")}
    slots = counts["A4"] * 5 + counts["A9"] * 4 + counts["B4"] * 3
    return dict(
        blocks=len(jobs),
        modules=counts,
        terminal_slots=slots,
        streams_P=[24, 25, 26, 27, 28, 29],
        streams_T=[24, 25],
        devices={"4": 6, "9": 2},
    )


def available(root, jobs):
    if (root / "PAUSE").exists() or (root / "SEALED.json").exists():
        return []
    owned = set(os.listdir(root / "claims"))
    failed = set(os.listdir(root / "halt"))
    todo = [k for k in jobs if k not in owned and k[:2] not in failed]
    random.SystemRandom().shuffle(todo)
    # Start all treatments early. Give the longer P streams time to drain.
    todo.sort(key=lambda k: (jobs[k][2] not in (None, 24, 40, 80, 200), jobs[k][1].startswith("T")))
    return todo


def claim(root, jobs, owner):
    while True:
        keys = available(root, jobs)
        if not keys:
            return None
        for name in keys:
            if (root / "PAUSE").exists():
                return None
            if (root / "halt" / name[:2]).exists():
                continue
            p = root / "claims" / name
            try:
                p.mkdir(mode=0o700)
            except FileExistsError:
                continue
            files.write_once(p / "owner.json", dict(owner=owner, job=name, start=time.time()))
            return name


def recover(root, jobs, plan):
    """Caller holds exclusive lock. No adaptive dependents in G04."""
    check(not (root / "SEALED.json").exists(), "already sealed")
    claims = set(os.listdir(root / "claims"))
    blocks = {f.stem for f in (root / "blocks").glob("*.json")}
    check(blocks <= claims <= jobs.keys(), "unexpected claim or output")
    unverified = []
    for name in sorted(claims):
        claim = root / "claims" / name
        if name not in blocks:
            unverified.append(name)
            continue
        owner = files.read(claim / "owner.json")["owner"]
        b = files.read(root / "blocks" / (name + ".json"))
        check(b["name"] == name and b["batch"] == plan["batch"] and b["owner"] == owner, "foreign block")
        rec = root / "receipts" / (owner + ".json")
        if not rec.exists():
            unverified.append(name)
            continue
        receipt = files.read(rec)
        check(receipt["batch"] == plan["batch"] and receipt["owner"] == owner, "foreign receipt")
        if not receipt["verified"]:
            unverified.append(name)
        else:
            check(name in receipt["completed"], "missing receipt entry")
    dst = root / "retired" / str(time.time_ns())
    (dst / "unverified").mkdir(parents=True, mode=0o700)
    for name in unverified:
        f = root / "blocks" / (name + ".json")
        if f.exists():
            f.rename(dst / "unverified" / f.name)
        (root / "claims" / name).rename(dst / "unverified" / name)
    (dst / "halt").mkdir()
    for f in (root / "halt").iterdir():
        f.rename(dst / "halt" / f.name)
    return dict(isolated=len(unverified), verified_preserved=len(claims) - len(unverified))
