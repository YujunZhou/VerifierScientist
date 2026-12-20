"""Fixed-length historical DAG, synthetic regression tests only."""

from vs.rollout import nonce
from vs.study import check_risk, summarize

DOMAINS = ("finance", "daily_life")
SEEDS = (11, 23, 37, 53, 71)
STYLES = ("original", "policy", "template", "excerpt")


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
    # Optional extensions must not spend the budget before the locked panel.
    extras = reserve and scope == "full" and (not final or done("release"))
    eligible = {}
    for d in DOMAINS:

        def job(suffix, kind, deps=(), pri=50, **params):
            return add(d + "." + suffix, dict(kind=kind, domain=d, **params), deps, pri)

        if extras:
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
        if scope == "full" and done(d + ".probe.first.8"):
            for code in ("timing", "noise"):
                job(
                    code,
                    "diagnose",
                    [d + ".probe.first.8"],
                    2 if code == "timing" else 3,
                    mode=code,
                )
        if scope == "full" and extra_worker and chosen:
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
        if timing == "writer" and scope == "full":
            job("writer.noise", "diagnose", [gate], 3, mode="noise", timing=timing)

        def train(
            arm,
            seed,
            stop,
            priority,
            start=0,
            base=None,
            rule="0",
            scale=1.0,
            extra=(),
            native_groups=0,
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
                                native_groups=native_groups,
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
        arms = {"R", "U", "S28", "Direct", "Direct0"}
        # The numerical rule IDs are local aliases assigned AFTER discovery.
        # Only serialized validated programs, never ordinal IDs, reach the judge.
        for seed in seeds:
            for a in ("Direct", "Direct0"):
                train(a, seed, 112, 25, 28, "R")
            parent = name(d, "R", seed, 28)
            if not done(parent):
                continue

            def link(label, arm, end=112, **fields):
                return job(
                    f"alias.{label}.{seed}",
                    "alias",
                    [parent],
                    24,
                    arm=label,
                    other=arm,
                    end=end,
                    seed=seed,
                    **fields,
                )

            fixed = job(f"fixed.{seed}", "fixed", [gate], 17, timing=timing, seed=seed)
            if done(fixed):
                link(
                    "Fixed",
                    q.result(fixed).get("style", "original"),
                    abstained=int(q.result(fixed).get("winner") is None),
                )
            if scope == "full":
                job(f"controls.{seed}", "controls", [gate], 4, seed=seed)
            pool = job(
                f"rules.{seed}",
                "rules",
                [parent],
                5,
                timing=timing,
                parent=parent,
                seed=seed,
            )
            if not done(pool):
                continue
            search = q.result(pool)
            programs = search["programs"]
            choices = search["unique"]
            if (
                not choices
                or choices[0] != "0"
                or set(programs) != set(choices)
                or programs["0"] != "0"
            ):
                raise ValueError("inconsistent candidate manifest")
            train(
                "DirectMatched", seed, 112, 25, 28, "R", native_groups=32 * len(choices)
            )
            arms.add("DirectMatched")
            physical = {k: ("R" if k == "0" else "Rule" + k) for k in choices}
            for k in choices[1:]:
                arm = physical[k]
                arms.add(arm)
                train(arm, seed, 112, 22, 28, "R", programs[k], extra=(pool,))
            mapping = {v: physical[k] for k, v in programs.items()}
            for label, field in (
                ("Greedy", "greedy_program"),
                ("OnePass", "first_program"),
                ("MultiPass", "top_program"),
            ):
                program = "0" if search.get("t_no_coverage") else search.get(field, "0")
                if program in mapping:
                    link(label, mapping[program], abstained=int(program == "0"))
                else:
                    train(label, seed, 112, 23, 28, "R", program, extra=(pool,))
                    arms.add(label)
                    mapping[program] = label
            # Every candidate, including rejected-by-selection rules, gets a
            # blind long endpoint. No proposal receives these outcomes.
            for arm in physical.values():
                short = name(d, arm, seed, 35)
                if done(short):
                    job(
                        f"short.{arm}.{seed}",
                        "eval",
                        [short],
                        40,
                        parent=short,
                        style="policy",
                        timing=timing,
                        n=32,
                        split="V",
                    )
            if len(choices) == 1 or search.get("t_no_coverage"):
                for label in (
                    "Fit",
                    "Step",
                    "Static",
                    "Rand",
                    "Scale",
                    "CostFit",
                    "CostStatic",
                    "StepGate",
                    "Cov",
                    "StaticF",
                    "StepF",
                ):
                    link(label, "R", abstained=1)
                link("CostDirect", "Direct", abstained=1)
                continue
            fit = job(
                f"fit.{seed}",
                "fit",
                [pool],
                6,
                timing=timing,
                parent=parent,
                seed=seed,
                rules=programs,
            )
            static = job(
                f"static.{seed}",
                "static",
                [pool],
                6,
                timing=timing,
                parent=parent,
                seed=seed,
                rules=programs,
            )
            trials = [
                job(
                    f"trial.{seed}.{k}",
                    "trial",
                    [pool],
                    7,
                    timing=timing,
                    parent=parent,
                    seed=seed,
                    candidate=k,
                    rule=("sham" if k == "sham" else programs[k]),
                    stream="trial",
                    count=len(choices),
                )
                for k in choices + ["sham"]
            ]
            if not all(done(x) for x in trials):
                continue
            pick = job(
                f"choose.{seed}",
                "choose",
                trials + [static],
                8,
                trials=trials,
                static=static,
                seed=seed,
            )
            if not all(done(x) for x in (pick, fit, static)):
                continue
            selected = {
                "Rand": choices[1 + nonce("random", seed) % (len(choices) - 1)],
                "Fit": q.result(fit)["winner"],
                "Static": q.result(static)["winner"],
                "Step": q.result(pick).get("by_S", q.result(pick)["winner"]),
                "StepGate": q.result(pick)["winner"],
                "StepF": q.result(pick).get("by_F"),
                "StaticF": q.result(static).get("by_F"),
                "Cov": q.result(static).get("by_cov"),
            }
            for label, k in selected.items():
                link(label, physical[k or "0"], abstained=int(k is None))
            best = selected["Step"] or "0"
            mult, err = search["scale"].get(best, (1.0, None))
            if best == "0" or (mult == 1 and err is not None and err <= 0.005):
                link("Scale", "R", matched=int(best != "0"))
            elif err is not None and err <= 0.005:
                arms.add("Scale")
                train("Scale", seed, 112, 26, 28, "R", "0", mult)
            else:
                job(f"unmatched.{seed}", "gap", [pick], 35, matched=0)
            if scope != "full":
                continue
            for label, selection in (
                ("Direct", None),
                ("Fit", fit),
                ("Static", static),
            ):
                arm = physical[selected[label] or "0"] if selection else "Direct"
                original = name(d, arm, seed, 112)
                if not done(original):
                    continue
                # Track actual per-seed costs, not a one-off trial amortised
                # over seeds. Use the last complete interval as the next estimate.
                remaining = (
                    sum(q.result(t)["seconds"] for t in trials)
                    + q.result(pick)["seconds"]
                )
                remaining += (
                    search["seconds"]
                    if selection is None
                    else -q.result(selection)["seconds"]
                )
                extra = "Cost" + label
                prev = original
                for end in range(119, 169, 7):
                    price = q.result(prev)["seconds"]
                    if remaining < price:
                        break
                    endpoint = name(d, extra, seed, end)
                    if not done(endpoint):
                        train(
                            extra,
                            seed,
                            end,
                            51,
                            end - 7,
                            arm if end == 119 else extra,
                            q.payload(original)["rule"],
                        )
                        prev = None
                        break
                    remaining -= q.result(endpoint)["seconds"]
                    prev = endpoint
                if prev:
                    pp = q.payload(prev)
                    link(extra, pp["arm"], pp["end"], residual_seconds=remaining)
                    if prev != original:
                        job(
                            f"confirm.{extra}.{seed}",
                            "eval",
                            [prev],
                            45,
                            parent=prev,
                            style="policy",
                            timing=timing,
                            n=32,
                            split="V",
                        )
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
        if not extras:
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
                for a in ("R", "Fit", "Static", "Step", "Direct"):
                    alias = f"{d}.alias.{a}.{s}"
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
        failures = [
            k
            for k, v in state.items()
            if v in ("failed", "skipped")
            and not (
                ".alt." in k or ".controls." in k or k.endswith((".noise", ".timing"))
            )
        ]
        if failures:
            add("incomplete", dict(kind="gap", missing=len(failures)), pri=1)
            return
        available = [
            d for d in eligible if all(done(name(d, "R", s, 112)) for s in SEEDS)
        ]
        if not available:
            add("incomplete", dict(kind="gap", missing=2), pri=1)
        if available:
            costs = {
                name(d, p["other"], p["seed"], p["end"])
                for d in available
                for k in state
                if k.startswith(d + ".alias.Cost") and done(k)
                for p in [q.payload(k)]
            }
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
                        or n in costs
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
        schedule(q, state, add, d, SEEDS, "target", alternate=extra_worker)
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
            if extra_worker and (
                not parent
                or (
                    q.payload(m)["end"] == 112
                    and q.payload(m)["arm"]
                    in ("R", "Direct", "Rule1", "Rule2", "Rule3")
                )
            ):
                add(
                    f"target.{d}.alt.{m}",
                    dict(
                        **params,
                        kind="eval",
                        alt=True,
                        split="target",
                        n=32 if d == "finance" else 24,
                    ),
                    [prep],
                    3,
                )
            for sys in external:
                if parent and (
                    q.payload(m)["arm"]
                    not in ("R", "Direct", "Rule1", "Rule2", "Rule3")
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
        required = [
            f"compare.target.{d}.{a}.Step"
            for d in q.payload("seal")["roster"]
            for a in (
                "Fit",
                "Static",
                "R",
                "Direct",
                "DirectMatched",
                "CostFit",
                "CostStatic",
                "CostDirect",
            )
        ]
        required.extend(
            f"compare.target.{d}.{baseline}.MultiPass"
            for d in q.payload("seal")["roster"]
            for baseline in ("OnePass", "Greedy", "R")
        )
        if extra_worker:
            required.extend(
                f"compare.target.{d}.alt.Static.Step"
                for d in q.payload("seal")["roster"]
            )
        required.extend(
            f"compare.target.{d}.regret" for d in q.payload("seal")["roster"]
        )
        if finals and all(map(done, finals + required)):
            add("release", dict(kind="release", required=required), finals, 1)
        elif not any(v in ("pending", "running") for v in state.values()):
            add(
                "incomplete",
                dict(
                    kind="gap", missing=sum(not done(x) for x in set(finals + required))
                ),
                pri=1,
            )
