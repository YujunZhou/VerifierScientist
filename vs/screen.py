"""One predeclared training seed per exploratory run. No target release."""

from .campaign import Graph, PARENTS
from .plan import DOMAINS
from . import calibration

SEEDS = (11, 23, 37)
ARMS = ("R", "Open", "Enhanced", "Static")
N, B, H = 64, 16, 4


def validate(seed, arms):
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError("screen seed")
    if tuple(arms) not in (ARMS, ARMS[:3], ("R", "Open", "Static")):
        raise ValueError("screen contrasts")
    if seed == 11 and tuple(arms) != ARMS:
        raise ValueError("first screen requires the complete panel")


def prepare(g, d, survey, timing, seed, budget):
    # The same R trajectory is the reference arm, with no independent pilot root.
    base = None
    states, measures, pairs = [], {}, {}
    kw = dict(domain=d, timing=timing, seed=seed, screen=True)
    name = f"{d}.R.{seed}"
    for step in (0, 16, 32, 64):
        if step:
            base = g.job(
                f"{name}.train.{step}",
                "train",
                [base or survey],
                4,
                parent=base,
                arm="R",
                start=step // 2 if step > 16 else 0,
                end=step,
                pilot=True,
                rule="0",
                scale=1.0,
                horizon=N,
                **kw,
            )
            states.append(base)
        if step < 64:
            measures[step] = g.job(
                f"{name}.measure.{step}",
                "pilot_panel",
                [base or survey],
                3,
                parent=base,
                step=step,
                anchor=step in PARENTS,
                **kw,
            )
        if step in PARENTS:
            pairs[step] = [
                g.job(
                    f"{name}.null.{step}.{arm}",
                    "pilot_fork",
                    [base or survey],
                    5,
                    parent=base,
                    step=step,
                    arm=arm,
                    mode="short",
                    screen_h=H,
                    **kw,
                )
                for arm in ("R", "AA")
            ]
    receipt = g.job(
        name + ".complete",
        "finish",
        states,
        6,
        arm="R",
        parent=base,
        events=[],
        states=states,
        branches=[],
        adopted=0,
        attempts=0,
        rollbacks=0,
        horizon=N,
        rule="0",
        **kw,
    )
    return g.job(
        d + ".lock",
        "lock",
        [
            receipt,
            survey,
            *measures.values(),
            *(k for pair in pairs.values() for k in pair),
        ],
        7,
        survey=survey,
        states=states,
        measures={str(k): v for k, v in measures.items()},
        pairs={str(k): v for k, v in pairs.items()},
        p_budget=budget,
        **kw,
    )


def lock(q, p):
    """Single-seed guardrails. Never infer a plateau or fit h on one root."""

    def sample(key):
        return q.document(key, "sample.json")

    survey = sample(p["survey"])
    log = [row for key in p["states"] for row in q.document(key, "families.json")]
    if len(log) != N:
        raise ValueError("incomplete reference")
    windows = calibration.window([log], survey["reachable"], survey["all_families"])
    measures = {int(s): sample(k) for s, k in p["measures"].items()}
    noise = [measures[t]["noise"]["noise"] for t in PARENTS]
    pairs = []
    for t in PARENTS:
        left, right = p["pairs"][str(t)]
        pairs.append(
            dict(
                arm="AA",
                parent=t,
                static=measures[t]["static"]["AA"],
                forks={H: (sample(left)[str(H)], sample(right)[str(H)])},
            )
        )
    block = calibration._nulls(dict(seed=p["seed"], trials=pairs))
    steps = [x[str(H)] for x in block["streams"]["step"]]
    nulls = steps + block["streams"]["static"] + block["streams"]["shuffle"]
    valid = [x for x in nulls if x and x["coverage"]]
    threshold = max(
        [0.03]
        + [abs(x["delta"]) for x in valid]
        + [abs(x["delta"]) for x in block["streams"]["synthetic"] if x["coverage"]]
    )
    declines = [
        calibration._paired_interval(
            measures[0]["actual"], measures[t]["actual"], p["seed"] + t
        )
        for t in (16, 32)
    ]
    costs = calibration.budget(N, B, H)
    reason = next(
        (
            label
            for ok, label in (
                (windows["windows"][str(B)]["pass_rate"] >= 0.9, "coverage"),
                (len(valid) == len(nulls), "null_coverage"),
                (all(v is not None for v in noise), "judge_noise"),
                (all("Y" in v for v in declines), "coverage"),
                (
                    not all(v[m][1] < -0.10 for v in declines for m in ("Y", "S")),
                    "collapse",
                ),
                (p["p_budget"] >= costs["P"], "budget"),
            )
            if not ok
        ),
        "ready",
    )
    bands = {
        f"band_{m}": max(
            [0.02]
            + [
                abs(x["changes"][m])
                for x in steps
                if x["coverage"] and x["changes"][m] is not None
            ]
        )
        for m in ("C", "Y")
    }
    return dict(
        ready=reason == "ready",
        reason=reason,
        screen=True,
        seed=p["seed"],
        B=B,
        N=N,
        h=H,
        L=costs["L"],
        W=costs["W"],
        A=costs["A"],
        budget=costs,
        default="Step",
        noise=max([1e-6] + [v for v in noise if v is not None]),
        threshold=threshold,
        declines=declines,
        window=windows,
        nulls=block,
        **bands,
    )


def expand(q, seed, arms, budget):
    validate(seed, arms)
    g = Graph(q)
    boot = g.job("preflight", "preflight", [], 0)
    if not g.done(boot) or not g.read(boot)["passed"]:
        if g.done(boot):
            g.job("incomplete", "gap", [boot], 80, missing=2)
        g.flush()
        return
    paths, locks = {}, {}
    for d in DOMAINS:
        key = g.pilot(d, N, budget, False, screen_seed=seed)
        if not key or not g.done(key):
            continue
        locks[d] = key
        if not g.read(key)["ready"]:
            continue
        paths[d] = {"R": [q.payload(key)["states"][-1]]}
        for arm in arms[1:]:
            end = g.path(d, arm, seed, key, 15)
            if end:
                paths[d][arm] = [end]
    if len(locks) == len(DOMAINS):
        if not paths:
            g.job("incomplete", "gap", list(locks.values()), 80, missing=2)
        elif all(len(line) == len(arms) for line in paths.values()):
            roster = {d: [v[0] for v in line.values()] for d, line in paths.items()}
            controls = [k for k, t in g.issued.items() if t in ("lock", "finish")]
            seal = g.job(
                "seal",
                "seal",
                controls + sum(roster.values(), []),
                35,
                roster=roster,
                controllers=controls,
            )
            if g.done(seal):
                for d, line in paths.items():
                    timing = q.payload(locks[d])["timing"]
                    g.score(d, line, "V", [], timing, False, (), seeds=(seed,))
                    if "Enhanced" in line:
                        g.job(
                            f"V.{d}.explain.{seed}",
                            "explain",
                            [seal],
                            43,
                            domain=d,
                            split="V",
                            seed=seed,
                            timing=timing,
                        )
                must = [
                    k
                    for k, t in g.issued.items()
                    if t in ("eval", "compare", "explain")
                ]
                if must and all(map(g.done, must)):
                    g.job(
                        "release", "release", must, 48, required=must, source_only=True
                    )
    if not g.pending and not any(
        x in ("running", "pending") for x in g.snapshot.values()
    ):
        if not g.done("release"):
            g.job("incomplete", "gap", [], 80, missing=1)
    g.flush()
