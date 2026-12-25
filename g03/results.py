"""Validate both arms, sole ownership, node receipts and the complete design before release."""

from __future__ import annotations

from collections import defaultdict
import json
import os
import re
import tempfile
import zipfile

import prefix_probe as pp
import queue_g02 as files
import validation
from sources_g02 import check
import schedule as sched

FORMAT = "G03.1"
OWNER = r"(?:0[0-9]|1[01])-[a-f0-9]{12}"


def validate(block, row, job, batch):
    from role_pair import validate_pair

    required = "task family domain split i prompt router arms cost owner batch seconds usage"
    check(set(block) == set(required.split()), "unexpected block fields")
    check(tuple(block[x] for x in ("task", "i", "prompt", "router")) == job, "wrong job")
    check(
        block["domain"] == row.domain
        and block["family"] == row.family
        and block["split"] == row.split
        and row.alias == job[0],
        "wrong source",
    )
    check(
        re.fullmatch(OWNER, block["owner"])
        and block["batch"] == batch
        and validation.number(block["seconds"]),
        "block provenance",
    )
    physical = validate_pair({k: block[k] for k in ("arms", "cost")}, row, *job[1:])
    validation.usage(block["usage"])
    check(block["usage"] == physical, "wrong deduplicated usage")


def role_cost(blocks):
    totals = defaultdict(lambda: dict(pp.usage(), truncated=0, seconds=0.0))
    for b in blocks:
        c = b["cost"]
        counters = [("prefix_router", c["prefix"])]
        counters.extend((role, c[w][role]) for w in sched.SIZES for role in ("worker", "router"))
        for role, counter in counters:
            target = totals[role + "_" + counter["model"]]
            for k in target:
                target[k] += counter[k]
    return dict(totals)


def reconcile(root, plan, blocks):
    attempts = {p.stem: files.read(p) for p in (root / "attempts").glob("*.json")}
    receipts = {p.stem: files.read(p) for p in (root / "receipts").glob("*.json")}
    check(receipts.keys() <= attempts.keys(), "missing start record")
    by_owner = defaultdict(dict)
    for name, b in blocks.items():
        owner = files.read(root / "claims" / name / "owner.json")
        check(owner["job"] == name and owner["owner"] == b["owner"], "wrong owner")
        by_owner[b["owner"]][name] = b
    retired = list((root / "retired").glob("*/dependent/*.json"))
    for f in retired:
        b = files.read(f)
        check(b["batch"] == plan["batch"] and f.stem not in by_owner[b["owner"]], "retired block")
        by_owner[b["owner"]][f.stem] = b
    # The retired claim itself records a lost, previously accepted file.
    # Keep the old charge but only the rebuilt block contributes to analysis.
    missing = defaultdict(set)
    for marker in (root / "retired").glob("*/unverified/*/owner.json"):
        claim = files.read(marker)
        owner, name = claim["owner"], marker.parent.name
        check(name == claim["job"] and owner in attempts, "retired claim")
        old = receipts.get(owner)
        if old and old["verified"] and name in old["completed"]:
            check(
                not (marker.parent.parent / (name + ".json")).exists() and name not in by_owner[owner],
                "unexpected retired copy",
            )
            missing[owner].add(name)
    # Only count known lost work when there is no receipt. If a receipt
    # exists its total already includes the corresponding block requests.
    orphaned = []
    for f in (root / "retired").glob("*/unverified/*.json"):
        b = files.read(f)
        check(b["owner"] in attempts and b["batch"] == plan["batch"], "archived usage identity")
        if b["owner"] not in receipts:
            validation.usage(b["usage"])
            orphaned.append(b["usage"])
    check(by_owner.keys() <= receipts.keys(), "missing node receipt, recover after all nodes exit")
    fingerprints = set()
    for owner, attempt in attempts.items():
        check(
            re.fullmatch(OWNER, owner)
            and attempt["owner"] == owner
            and attempt["batch"] == plan["batch"],
            "attempt identity",
        )
        if owner not in receipts:
            continue
        r = receipts[owner]
        check(
            r["owner"] == owner and r["batch"] == plan["batch"] and validation.number(r["gpu_hours"]),
            "receipt identity",
        )
        for key in ("usage", "warmup_usage"):
            validation.usage(r[key])
        check(not r["success"] or r["verified"], "unverified success")
        if not r["verified"]:
            check(owner not in by_owner, "unverified result, recover after all nodes exit")
            continue
        check(
            sorted(r["completed"]) == sorted(set(by_owner[owner]) | missing[owner]),
            "receipt list mismatch",
        )
        known = pp.totals([b["usage"] for b in by_owner[owner].values()])
        check(all(known[k] <= r["usage"][k] for k in pp.TOKENS), "token undercount")
        if r["success"] and not missing[owner]:
            check(known == r["usage"], "token mismatch")
        for size in sched.SIZES:
            digest = r["models"][size]
            check(
                digest["base"] == plan["models"][size]["sha256"]
                and digest["tokenizer"] == plan["models"][size]["tokenizer"]
                and re.fullmatch("[a-f0-9]{64}", digest["tokenizer"]),
                "wrong frozen model",
            )
            check(
                r["checks"][size]
                == [dict(temperature=t, requests=8, seed=11, matched=True) for t in (0.0, 0.7)],
                "warmup",
            )
        fingerprints.add(tuple(r["models"][s]["tokenizer"] for s in sched.SIZES))
    check(len(fingerprints) == 1, "tokenizer drift across nodes")
    done = (
        receipts.keys() == attempts.keys()
        and all(r["success"] for r in receipts.values())
        and not any((root / "retired").iterdir())
    )
    return dict(
        status="complete" if done else "complete_after_retry",
        tokenizers=dict(zip(sched.SIZES, next(iter(fingerprints)))),
        attempts=len(attempts),
        missing_receipts=len(attempts) - len(receipts),
        failed_attempts=sum(not r["success"] for r in receipts.values()),
        retired_dependent_blocks=len(retired),
        recorded_process_gpu_hours=sum(r["gpu_hours"] for r in receipts.values()),
        process_timing_complete=receipts.keys() == attempts.keys(),
        lost_verified_files=sum(map(len, missing.values())),
        recovered_orphan_tokens=pp.totals(orphaned),
        token_total_is_lower_bound=not done,
        all_recorded_tokens=pp.totals(
            orphaned + [r[k] for r in receipts.values() for k in ("usage", "warmup_usage")]
        ),
    )


def collect(root, plan, rows):
    from scale_analysis import summarize

    target = root / "return.zip"
    check(not target.exists(), "batch already sealed")
    check(not (root / "PAUSE").exists(), "paused")
    jobs = sched.grid(rows)
    base = {}
    blocks = {}
    for wave in (0, 1):
        for job in jobs:
            name = sched.tag(job)
            path = sched.path(root, job)
            check(path.is_file(), "missing block " + name)
            block = files.read(path)
            validate(block, rows[job[0]], job, plan["batch"])
            blocks[name] = block
            if wave == 0 and block["split"] == "P":
                base[job] = block
        if wave == 0:
            decision = sched.signal(base, rows)
            check(decision == sched.decision(root, rows), "expansion decision changed")
            jobs = sched.grid(rows, True) if decision["expand"] else []
    check(
        {p.name for p in (root / "blocks").glob("*.json")} == {k + ".json" for k in blocks}
        and set(os.listdir(root / "claims")) == set(blocks),
        "unexpected block or claim",
    )
    receipt = reconcile(root, plan, blocks)
    data = list(blocks.values())
    stats = summarize(data)
    reached = sum(b["arms"]["4"]["handoff"] for b in data)
    costs = role_cost(data)
    tokens = pp.totals([b["usage"] for b in data])
    check(tokens == pp.totals(list(costs.values())), "cost attribution")
    meta = {
        k: plan[k]
        for k in (
            "format",
            "batch",
            "head",
            "base_head",
            "pack",
            "g02_pack",
            "seed",
            "source_sha256",
            "models",
            "structure",
            "nodes",
            "versions",
        )
    }
    meta.update(
        receipt,
        expansion=decision,
        prefixes=len(blocks),
        paired_handoffs=reached,
        terminal_slots=2 * len(blocks),
        shared_no_handoff=len(blocks) - reached,
        generated_terminal_paths=len(blocks) + reached,
        task_tokens=tokens,
        role_cost=costs,
        cost_note="Sum of generation latencies is not allocation time. Report scheduler billing separately.",
        core=[{k: s[k] for k in ("wave", "domain", "split", "roots", "main")} for s in stats["strata"]],
    )
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
        name = tmp.name
    try:
        with zipfile.ZipFile(name, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for filename, obj in [("summary.json", meta), ("analysis.json", stats)]:
                z.writestr(
                    filename, json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
                )
        os.link(name, target)
    finally:
        os.unlink(name)
    print(meta["status"], meta["prefixes"], "prefixes", meta["terminal_slots"], "slots RETURN return.zip")
