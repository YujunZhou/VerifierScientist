"""Predeclared contrasts. Only paired numeric aggregates may leave work storage."""

from pathlib import Path
import json

PAIRS = (
    ("Fit", "Step"),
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


def schedule(q, state, add, d, seeds, split):
    target = split == "target"

    def resolve(arm):
        alias = d + ".alias." + arm
        if state.get(alias) == "done":
            arm = q.payload(alias)["other"]
        if arm in ("template", "original", "policy", "excerpt"):
            k = (f"target.{d}." if target else f"{d}.base.") + arm
            return [k] * len(seeds)
        if target:
            a, k = ("R", 28) if arm == "R28" else (arm, 112)
            return [f"target.{d}.{d}.{a}.{s}.{k}" for s in seeds]
        return [f"{d}.confirm.{arm}.{s}" for s in seeds]

    for a, b in PAIRS:
        left, right = resolve(a), resolve(b)
        deps = sorted(set(left + right))
        if all(state.get(n) == "done" for n in deps):
            add(
                f"compare.{split}.{d}.{a}.{b}",
                dict(
                    kind="compare",
                    domain=d,
                    split=split,
                    left=left,
                    right=right,
                    names=[a, b],
                    seeds=list(seeds),
                ),
                deps,
                47,
            )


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
    if p["left"] == p["right"]:
        return dict(shared=1, support=0, unsupported=1, uncertain=0, delta=0.0)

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

    out = analyze(panel("left"), panel("right"), families)
    (work / "paired.json").write_text(json.dumps(out, sort_keys=True, allow_nan=False))
    effect = out["metrics"]["S"]
    label = out["bonferroni_assessment"]
    return dict(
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
