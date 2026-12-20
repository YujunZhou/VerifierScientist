"""Predeclared contrasts. Only paired numeric aggregates may leave work storage."""

import json
from pathlib import Path

PAIRS = (
    ("Fit", "Step"),
    ("Static", "Step"),
    ("Greedy", "Step"),
    ("OnePass", "Step"),
    ("OnePass", "MultiPass"),
    ("Greedy", "MultiPass"),
    ("R", "MultiPass"),
    ("MultiPass", "Step"),
    ("StepGate", "Step"),
    ("StaticF", "StepF"),
    ("Cov", "Step"),
    ("Fixed", "Step"),
    ("DirectMatched", "Step"),
    ("CostFit", "Step"),
    ("CostDirect", "Step"),
    ("CostStatic", "Step"),
    ("R28", "R"),
    ("R", "S28"),
    ("R", "U"),
    ("R", "S14"),
    ("Direct0", "Direct"),
    ("S28", "Step"),
    ("Scale", "Step"),
    ("Direct", "Step"),
    ("R", "Step"),
    ("Rand", "Step"),
    ("template", "Step"),
    ("original", "Step"),
    ("policy", "Step"),
    ("excerpt", "Step"),
    ("template", "R"),
    ("Fit", "Direct"),
)


def schedule(q, state, add, d, seeds, split, alternate=False):
    target = split == "target"

    def resolve(arm):
        if arm in ("template", "original", "policy", "excerpt"):
            k = (f"target.{d}." if target else f"{d}.base.") + arm
            return [k] * len(seeds)
        names = []
        for s in seeds:
            a, end = ("R", 28) if arm == "R28" else (arm, 112)
            alias = f"{d}.alias.{arm}.{s}"
            if state.get(alias) == "done":
                p = q.payload(alias)
                a, end = p["other"], p["end"]
            if a in ("template", "original", "policy", "excerpt"):
                names.append((f"target.{d}." if target else f"{d}.base.") + a)
            elif target:
                names.append(f"target.{d}.{d}.{a}.{s}.{end}")
            else:
                key = "R28" if end == 28 else a
                names.append(f"{d}.confirm.{key}.{s}")
        return names

    def alias(arm, s):
        label = f"{d}.alias.{arm}.{s}"
        return q.payload(label) if state.get(label) == "done" else {}

    paths = {}
    deps = []
    for s in seeds:
        pool = f"{d}.rules.{s}"
        if state.get(pool) != "done":
            break
        choices = q.result(pool)["unique"]
        physical = {k: ("R" if k == "0" else "Rule" + k) for k in choices}
        table = {v: k for k, v in physical.items()}
        wanted = ("Step", "Fit", "Static")
        if not all(alias(a, s) for a in wanted):
            break
        chosen = {
            a: None if alias(a, s).get("abstained") else table[alias(a, s)["other"]]
            for a in wanted
        }
        short = {} if target else {k: f"{d}.short.{v}.{s}" for k, v in physical.items()}
        candidates = {
            k: (f"target.{d}.{d}.{v}.{s}.112" if target else f"{d}.confirm.{v}.{s}")
            for k, v in physical.items()
        }
        paths[str(s)] = dict(short=short, candidates=candidates, chosen=chosen)
        deps.extend([*short.values(), *candidates.values()])
    if len(paths) == len(seeds) and all(state.get(k) == "done" for k in deps):
        add(
            f"compare.{split}.{d}.regret",
            dict(kind="regret", domain=d, split=split, paths=paths),
            deps,
            46,
        )

    def register(a, b, alt=False):
        left, right = resolve(a), resolve(b)
        if alt:
            prefix = f"target.{d}."
            left, right = (
                [x.replace(prefix, prefix + "alt.", 1) for x in keys]
                for keys in (left, right)
            )
        deps = sorted(set(left + right))
        if all(state.get(n) == "done" for n in deps):
            add(
                f"compare.{split}.{d}." + ("alt." if alt else "") + f"{a}.{b}",
                dict(
                    kind="compare",
                    domain=d,
                    split=split,
                    left=left,
                    right=right,
                    names=[a, b],
                    alt=alt,
                    abstentions=sum(
                        any(alias(label, s).get("abstained", 0) for label in (a, b))
                        for s in seeds
                    ),
                    shared_seeds=sum(x == y for x, y in zip(left, right, strict=True)),
                    seeds=list(seeds),
                ),
                deps,
                47,
            )

    for a, b in PAIRS:
        register(a, b)
        if (
            alternate
            and target
            and b == "Step"
            and a
            in (
                "Static",
                "Fit",
                "R",
                "Direct",
                "original",
                "template",
                "policy",
                "excerpt",
            )
        ):
            register(a, b, True)


def validate_panel(rows, eligibility, n):
    from .plan import SEEDS

    if set(rows) != set(map(str, SEEDS)):
        raise ValueError("incomplete seed roster")
    for observations in rows.values():
        if observations.keys() != eligibility.keys():
            raise ValueError("task roster changed")
        for key, repeats in observations.items():
            if len(repeats) != n or any(
                (r["Y"] is not None) != eligibility[key] for r in repeats
            ):
                raise ValueError("invalid repeat count or eligibility")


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
        )
        return rows

    shared = p["left"] == p["right"]
    left = panel("left")
    count = p.get("abstentions", 0)
    meta = dict(abstentions=count, shared_seeds=p.get("shared_seeds", 0))
    if shared:
        row = dict(
            **meta,
            n_seeds=len(p["seeds"]),
            shared=1,
            support=0,
            unsupported=int(not count),
            uncertain=int(bool(count)),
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
    if count and label == "support":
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
