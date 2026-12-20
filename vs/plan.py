"""Deterministic expansion. One dispatcher tick can never change an existing definition."""

from .comparison import schedule
from .study import check_risk, summarize
from .rollout import nonce

DOMAINS = ("finance", "daily_life")
SEEDS = (11, 23, 37, 53, 71)
STYLES = ("original", "policy", "template", "excerpt")


def checkpoints(stop):
    return sorted(set(range(0, stop + 1, 7)) | ({24, 26} if stop >= 28 else set()))


def name(d, arm, seed, k):
    return f"{d}.{arm}.{seed}.{k}"


def early(q, d):
    """Only source data enter this decision. A missing endpoint is never zero."""

    def get(a, s, k):
        return q.result(name(d, a, s, k)).get("eval") or {}

    dips = 0
    for s in SEEDS:
        y = [get("R", s, k).get("Y") for k in (7, 21, 28)]
        if None in y:
            return False
        dips += y[0] - (y[1] + y[2]) / 2 >= 0.03
    u, v = (summarize([get(a, s, 112) for s in SEEDS]) for a in ("R", "S28"))
    if u.get("Y") is None or v.get("Y") is None:
        return False
    return dips >= 3 and (not check_risk(u, v) or v["Y"] - u["Y"] < 0.03)


def expand(
    q, *, scope="full", reserve=True, extra_worker=False, final=False, external=()
):
    if scope not in ("pilot", "full", "demo"):
        raise ValueError(scope)
    state = q.status()
    added = []

    def done(k):
        return state.get(k) == "done"

    def add(n, p, deps=(), pri=50):
        if n not in state:
            q.add(n, p, deps=list(deps), priority=pri)
            added.append(n)
        return n

    boot = add("preflight", dict(kind="preflight"), pri=0)
    if not done(boot) or not q.result(boot)["passed"]:
        return
    sealed = "seal" in state
    eligible = {}
    for d in DOMAINS:

        def job(suffix, kind, deps=(), pri=50, **params):
            return add(d + "." + suffix, dict(kind=kind, domain=d, **params), deps, pri)

        if reserve and scope == "full":
            job("paired-sim", "simcheck", [boot], 145)
        prior = boot
        chosen = None
        for pos in ("first", "writer"):
            for n in (8, 16):
                probe = job(f"probe.{pos}.{n}", "probe", [prior], 1, timing=pos, n=n)
                if not done(probe):
                    break
                r = q.result(probe)
                prior = probe
                if r["passed"]:
                    chosen = (probe, pos)
                    break
                if r["reached"] < 4:
                    break
            if chosen or not done(probe):
                break
        if reserve and scope == "full" and done(d + ".probe.first.8"):
            for code in ("timing", "noise"):
                job(
                    code,
                    "diagnose",
                    [d + ".probe.first.8"],
                    120 if code == "timing" else 125,
                    mode=code,
                )
        if reserve and scope == "full" and extra_worker and chosen:
            for style in ("original", "template"):
                job(
                    "alt." + style,
                    "eval",
                    [boot],
                    130,
                    parent=None,
                    style=style,
                    timing=chosen[1] if chosen else "first",
                    n=8,
                    split="V",
                    alt=True,
                )
        if not chosen:
            continue
        gate, timing = chosen
        eligible[d] = timing

        def train(
            arm, seed, stop, priority, start=0, base=None, rule="0", scale=1.0, extra=()
        ):
            parent = name(d, base or arm, seed, start) if start else None
            for end in checkpoints(stop):
                if end <= start:
                    continue
                k = name(d, arm, seed, end)
                if not done(k):
                    deps = [parent or gate] + list(extra)
                    if all(done(x) for x in deps):
                        add(
                            k,
                            dict(
                                kind="train",
                                arm=arm,
                                domain=d,
                                seed=seed,
                                start=start,
                                end=end,
                                parent=parent,
                                timing=timing,
                                rule=rule,
                                scale=scale,
                            ),
                            deps,
                            priority,
                        )
                    return
                parent = k
                start = end

        first = name(d, "R", 11, 28)
        seeds = SEEDS if scope == "full" and done(first) else (11,)
        for seed in seeds:
            offset = 0 if seed == 11 else 5
            train("R", seed, 112, 10 + offset)
            train("U", seed, 112, 16 + offset)
            train("S28", seed, 112, 11 + offset, 28, "R")
        for style in STYLES:
            job(
                "base." + style,
                "eval",
                [gate],
                18,
                style=style,
                timing=timing,
                parent=None,
                split="V",
                n=32,
            )
        if scope == "pilot" or not done(first):
            continue
        pool = job("rules", "rules", [first], 5, timing=timing, parent=first)
        arms = {"R", "U", "S28", "Direct", "Direct0"}
        for seed in seeds:
            for a in ("Direct", "Direct0"):
                train(a, seed, 112, 25, 28, "R")
        if done(pool):
            choices = q.result(pool)["unique"]
            if len(choices) > 1:
                fit = job(
                    "fit", "fit", [pool], 6, timing=timing, parent=first, rules=choices
                )
                rand = choices[1 + nonce(20261221) % (len(choices) - 1)]
                if done(fit):
                    trial = [
                        job(
                            "trial." + k,
                            "trial",
                            [fit],
                            7,
                            timing=timing,
                            parent=first,
                            rule=k,
                        )
                        for k in choices + ["sham"]
                    ]
                    models = {"Rand": rand, "Fit": q.result(fit).get("winner")}
                    if all(done(k) for k in trial):
                        pick = job("choose", "choose", trial, 8, trials=trial)
                        if done(pick):
                            models["Step"] = q.result(pick).get("winner")
                    elif not any(state.get(k) in ("failed", "skipped") for k in trial):
                        models = {}
                    if models and (
                        "Step" in models
                        or any(state.get(k) in ("failed", "skipped") for k in trial)
                        or state.get(d + ".choose") in ("failed", "skipped")
                    ):
                        picked = {"0": "R"}
                        actual = {}
                        for a in ("Fit", "Step", "Rand"):
                            k = models.get(a)
                            if k is None:
                                continue
                            if k in picked:
                                job(
                                    "alias." + a,
                                    "alias",
                                    [fit],
                                    24,
                                    arm=a,
                                    other=picked[k],
                                )
                            else:
                                picked[k] = a
                                arms.add(a)
                                for s in seeds:
                                    train(a, s, 112, 22, 28, "R", k, extra=(fit,))
                            actual[a] = picked[k]
                        if models.get("Step") not in (None, "0"):
                            mult, err = q.result(pool)["scale"][models["Step"]]
                            if err is not None and err <= 0.005 and mult != 1:
                                arms.add("Scale")
                                for s in seeds:
                                    train("Scale", s, 112, 26, 28, "R", "0", mult)
                        if scope == "full" and "Step" in actual:
                            for a in ("Direct", actual.get("Fit")):
                                if not a:
                                    continue
                                for s in seeds:
                                    base = name(d, a, s, 112)
                                    if done(base):
                                        # Measured selection overhead amortized across the five training seeds.
                                        extra_seconds = sum(
                                            q.result(t)["seconds"] for t in trial
                                        ) / len(seeds)
                                        if a != "Direct":
                                            extra_seconds -= q.result(fit)[
                                                "seconds"
                                            ] / len(seeds)
                                        alt = "Cost" + a
                                        prev = base
                                        for end in range(119, 169, 7):
                                            price = q.result(prev)["seconds"] / 7
                                            if extra_seconds < price * 7:
                                                break
                                            n = name(d, alt, s, end)
                                            if not done(n):
                                                train(
                                                    alt,
                                                    s,
                                                    end,
                                                    51,
                                                    end - 7,
                                                    a if end == 119 else alt,
                                                    q.payload(base)["rule"],
                                                )
                                                break
                                            prev = n
                                            extra_seconds -= q.result(n)["seconds"]
        if scope == "full":
            ready = [name(d, a, s, 112) for a in ("R", "S28") for s in SEEDS]
            if all(map(done, ready)) and early(q, d):
                arms.add("S14")
                for s in SEEDS:
                    train("S14", s, 112, 40, 14, "R")
        for a in sorted(arms):
            for s in seeds:
                n = name(d, a, s, 112)
                if done(n):
                    job(
                        f"confirm.{a}.{s}",
                        "eval",
                        [n],
                        45,
                        parent=n,
                        style="policy",
                        timing=timing,
                        n=32,
                        split="V",
                    )
        if scope == "full":
            for s in seeds:
                n = name(d, "R", s, 28)
                if done(n):
                    job(
                        f"confirm.R28.{s}",
                        "eval",
                        [n],
                        45,
                        parent=n,
                        style="policy",
                        timing=timing,
                        n=32,
                        split="V",
                    )
            schedule(q, state, add, d, SEEDS, "V")
        if not reserve or scope != "full":
            continue
        for s in seeds:
            for k in checkpoints(112):
                base = name(d, "R", s, k)
                if k and done(base) and k not in (28, 112):
                    job(
                        f"curve.{s}.{k}",
                        "eval",
                        [base],
                        110,
                        parent=base,
                        style="policy",
                        timing=timing,
                        n=32 if k in (7, 14, 21, 28, 56, 84) else 8,
                        split="V",
                    )
            if extra_worker:
                for a in ("R", "Step", "Direct"):
                    alias = d + ".alias." + a
                    source_arm = q.payload(alias)["other"] if done(alias) else a
                    n = name(d, source_arm, s, 112)
                    if done(n) and not (source_arm == "R" and a == "Step"):
                        job(
                            f"alt.{a}.{s}",
                            "eval",
                            [n],
                            130,
                            parent=n,
                            style="policy",
                            timing=timing,
                            n=8,
                            split="V",
                            alt=True,
                        )
            if s in SEEDS[:3] and all(done(name(d, a, s, 112)) for a in ("R", "S28")):
                for a in ("R", "S28"):
                    train(a, s, 224, 140, 112, a)
        for s in (83, 97):
            train("R", s, 112, 150)
            train("S28", s, 112, 150, 28, "R")
    if not final or scope != "full":
        return
    # Close both independent campaigns only after all allowed source branches have settled.
    if not sealed:
        if added or any(v in ("pending", "running") for v in state.values()):
            return
        available = [
            d for d in eligible if any(done(name(d, "R", s, 112)) for s in SEEDS)
        ]
        if available:
            roster = {
                d: [
                    n
                    for n in sorted(state)
                    if done(n)
                    and n.startswith(d + ".")
                    and q.payload(n)["kind"] == "train"
                    and q.payload(n)["seed"] in SEEDS
                    and (
                        q.payload(n)["end"] == 112
                        or (
                            q.payload(n)["end"] == 28
                            and q.payload(n)["arm"] in ("R", "U")
                        )
                    )
                ]
                for d in available
            }
            add("seal", dict(kind="seal", roster=roster), pri=1)
        return
    if not done("seal"):
        return
    for d, models in q.payload("seal")["roster"].items():
        prep = add("holdout." + d, dict(kind="holdout", domain=d), ["seal"], 1)
        if not done(prep):
            continue
        schedule(q, state, add, d, SEEDS, "target")
        for m in models + list(STYLES):
            parent = m if m in models else None
            params = dict(
                domain=d,
                parent=parent,
                style="policy" if parent else m,
                timing=eligible[d],
            )
            add(
                "target." + d + "." + m,
                dict(
                    **params,
                    kind="eval",
                    split="target",
                    n=32 if d == "finance" else 24,
                ),
                [prep],
                2,
            )
            for sys in external:
                if parent and (
                    q.payload(m)["arm"] not in ("R", "Direct", "Step", "Fit")
                    or q.payload(m)["end"] != 112
                ):
                    continue
                add(
                    "external." + sys + "." + d + "." + m,
                    dict(**params, kind="external", system=sys),
                    ["seal"],
                    4,
                )

    # A complete expansion with no additions confirms that all sealed jobs exist.
    if not added and "release" not in state:
        finals = sorted(
            k
            for k in state
            if k.startswith(("holdout.", "target.", "external.", "compare.target."))
        )
        if finals and all(map(done, finals)):
            add("release", dict(kind="release"), finals, 1)
