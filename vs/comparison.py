"""Predeclared contrasts. Only paired numeric aggregates may leave work storage."""

import json
from pathlib import Path


def validate_panel(rows, eligibility, n, roster=None):
    from .plan import SEEDS

    if set(rows) != set(map(str, SEEDS if roster is None else roster)):
        raise ValueError("incomplete seed roster")
    for observations in rows.values():
        if observations.keys() != eligibility.keys():
            raise ValueError("task roster changed")
        for key, repeats in observations.items():
            if len(repeats) != n or any(
                (r["Y"] is not None) != eligibility[key] for r in repeats
            ):
                raise ValueError("invalid repeat count or eligibility")


def exposure(q, p):
    """Coverage diagnosis after freezing every method. No branch-level feedback."""
    from .campaign import ACTIVE

    if q.status().get("seal") != "done":
        raise PermissionError("controllers not sealed")
    out = dict(
        no_nomination=0,
        insufficient=0,
        retained=0,
        reverted=0,
        adopted_seeds=0,
        abstentions=0,
    )
    for seed in p["seeds"]:
        flags = set()
        for name in p["names"]:
            if name not in ACTIVE:
                continue
            key = f"{p['domain']}.{name}.{seed}.complete"
            finished = q.result(key)
            votes = [
                q.document(k, "sample.json")
                for k in q.payload(key)["events"]
                if q.payload(k)["kind"] == "vote"
            ]
            if not votes:
                flags.add("no_nomination")
            elif all(r["reason"] == "coverage" for r in votes):
                flags.add("insufficient")
            elif not any(r["accept"] for r in votes):
                flags.add("retained")
            if finished["rollbacks"]:
                flags.add("reverted")
            if finished["adopted"]:
                flags.add("adopted_seeds")
        if flags & {"no_nomination", "insufficient"}:
            flags.add("abstentions")
        for k in flags:
            out[k] += 1
    return out


def compute(q, p, cfg, work):
    from .analysis import analyze

    def load(f):
        return json.loads(f.read_text())

    d = p["domain"]
    folder = (
        q.artifacts("holdout." + d) / "data"
        if p["split"] == "target"
        else Path(cfg["data"]) / d
    )
    index = load(folder / "inventory.json")["tasks"]
    keys = load(folder / "manifest.json")[p["split"]]
    families = {k: index[k]["family"] for k in keys}

    def panel(arm):
        cache = {}
        rows = {}
        for s, j in zip(p["seeds"], p[arm], strict=True):
            if j not in cache:
                cache[j] = load(q.artifacts(j) / "observations.json")
            rows[str(s)] = cache[j]
        validate_panel(
            rows,
            {k: index[k]["has_y"] for k in keys},
            24 if p["split"] == "target" and d == "daily_life" else 32,
            roster=(cfg["screen_seed"],) if cfg.get("scope") == "screen" else None,
        )
        return rows

    shared = p["left"] == p["right"]
    left = panel("left")
    count = p.get("abstentions", 0)
    meta = dict(abstentions=count, shared_seeds=p.get("shared_seeds", 0))
    if p.get("online"):
        meta.update(exposure(q, p))
        count = meta["abstentions"]
    if shared:
        exploratory = cfg.get("scope") == "screen"
        row = dict(
            **meta,
            n_seeds=len(p["seeds"]),
            shared=1,
            support=0,
            unsupported=int(not count and not exploratory),
            uncertain=int(bool(count) or exploratory),
            delta=0.0,
        )
        (work / "paired.json").write_text(json.dumps(row, sort_keys=True))
        return row
    out = analyze(left, panel("right"), families)
    work_stats = out.get("work")
    if work_stats:
        meta.update(
            item_retention=work_stats["Y"]["paired_retention"],
            item_loss_floor=work_stats["Y"]["lost_lower"],
            item_gain_floor=work_stats["Y"]["gained_lower"],
            worker_net_delta=work_stats["worker"]["delta"]["net"],
        )
    out["selection_coverage"] = meta
    effect = out["metrics"]["S"]
    label = out["joint_assessment"]
    if count and label == "support" and not p.get("online"):
        label = "uncertain"
    out["claim_assessment"] = label
    (work / "paired.json").write_text(json.dumps(out, sort_keys=True, allow_nan=False))
    return dict(
        **meta,
        n_tasks=out["n_tasks"],
        n_seeds=out["n_seeds"],
        n_families=out["n_families"],
        shared=0,
        n_repeats=out["n_repeats"],
        n_eligible=out["n_eligible"],
        delta=effect and effect["delta"],
        low=effect and effect["ci975"][0],
        high=effect and effect["ci975"][1],
        support=int(label == "support"),
        uncertain=int(label == "uncertain"),
        unsupported=int(label == "unsupported"),
        eval={k: v["delta"] if v else None for k, v in out["metrics"].items()},
    )
