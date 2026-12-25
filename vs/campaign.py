"""Frozen-input online campaign. Only completed artifacts drive transitions.

Every name is a deterministic function of (direction, path, seed, global step,
branch). A restart replays decisions from receipts without repeating a query.
"""

from functools import lru_cache
from math import ceil
from .rollout import dump

from .plan import DOMAINS, SEEDS, STYLES

PILOT = (101, 103, 107)
ACTIVE = {
    "Open": "open",
    "Enhanced": "enhanced",
    "Five": "five",
    "Single": "open",
    "Static": "open",
    "Periodic": "open",
    "Text": "text",
    "Resample": "resample",
    "Greedy": "greedy",
    "Concentrated": "open",
}
CORE = (
    "R",
    "Open",
    "Enhanced",
    "Five",
    "Single",
    "Static",
    "Periodic",
    "DirectP",
    "DirectP0",
    "U",
    "Soft",
)
EXTRA = ("Text", "Resample", "Greedy", "Concentrated", "DirectPFull")
ALT = ("R", "Open", "Enhanced", "Static", "Single")
FORK_ARMS = ("R", "U", "Soft", "AA")
HORIZONS = (1, 2, 4, 8, 16)
PARENTS = (0, 16)


def next_grid(t, B, L):
    return t + B * ceil(L / B)


def routing(lock, arm):
    """Immutable opportunities, not a requirement to actually switch."""
    b, n, h = lock["B"], lock["N"], lock["h"]
    if any(type(v) is not int or v <= 0 for v in (b, n, h)):
        raise ValueError("invalid pilot decision")
    L = max(b, h)
    last = n - L
    if arm == "Periodic":
        grid = (
            sorted({(int(x * last / 2) // b) * b for x in (0, 1, 2)})
            if last >= 0
            else []
        )
    elif arm in ACTIVE:
        grid = list(range(0, last + 1, b))
    else:
        grid = []
    return grid, L, (1 if arm in ("Single", "Concentrated") else 3)


class Graph:
    def __init__(self, q):
        self.q = q
        self.snapshot = q.status()
        self.read = lru_cache(maxsize=None)(getattr(q, "receipt", q.result))
        self.issued = {}
        self.pending = []

    def done(self, k):
        return self.snapshot.get(k) == "done"

    def job(self, k, kind, deps, priority, **data):
        deps = list(dict.fromkeys(x for x in deps if x))
        if k in self.issued:
            if self.issued[k] != kind:
                raise ValueError("name collision")
            return k
        self.issued[k] = kind
        if k not in self.snapshot and all(self.done(x) for x in deps):
            self.pending.append(
                (k, dict(kind=kind, online=True, **data), deps, priority)
            )
        return k

    def flush(self):
        if self.pending and hasattr(self.q, "add_many"):
            self.q.add_many(self.pending)
        else:
            for k, p, deps, priority in self.pending:
                self.q.add(k, p, deps=deps, priority=priority)

    def pilot(self, d, cap, budget, demo, screen_seed=None):
        prev = "preflight"
        for timing in ("first", "writer"):
            for n in (8, 16):
                prev = self.job(
                    f"{d}.probe.{timing}.{n}",
                    "probe",
                    [prev],
                    1,
                    domain=d,
                    timing=timing,
                    n=n,
                )
                if not self.done(prev):
                    return
                result = self.read(prev)
                if result["passed"]:
                    break
                if result["reached"] < 4:
                    break
            if result["passed"]:
                break
        else:
            return self.job(
                d + ".lock",
                "lock",
                [prev],
                2,
                domain=d,
                stop="no_response",
                timing=timing,
            )
        gate = prev
        if not demo and screen_seed is None:
            for mode in ("timing", "noise"):
                self.job(
                    d + "." + mode,
                    "diagnose",
                    [gate],
                    14,
                    domain=d,
                    timing=timing,
                    mode=mode,
                )
        survey = self.job(d + ".survey", "survey", [gate], 2, domain=d, timing=timing)
        if not self.done(survey):
            return
        if not self.read(survey)["ready"]:
            return self.job(
                d + ".lock",
                "lock",
                [survey],
                2,
                domain=d,
                stop=self.read(survey).get("reason", "no_opportunity"),
                timing=timing,
            )
        if screen_seed is not None:
            from .screen import prepare

            return prepare(self, d, survey, timing, screen_seed, budget)
        roots = []
        for seed in PILOT[:1] if demo else PILOT:
            name = f"{d}.pilot.{seed}"
            kw = dict(domain=d, seed=seed, timing=timing)
            prior = None
            anchors = {}
            start = 0
            for step in (
                [0, 2]
                if demo
                else [s for s in (0, 8, 16, 32, 64, 128, 256) if s <= cap]
            ):
                if step:
                    prior = self.job(
                        f"{name}.R.{step}",
                        "train",
                        [prior or survey],
                        4,
                        **kw,
                        parent=prior,
                        arm="R",
                        step=step,
                        start=start,
                        end=step,
                        rule="0",
                        pilot=True,
                        scale=1.0,
                    )
                    if not self.done(prior):
                        break
                start = step
                anchors[step] = self.job(
                    f"{name}.measure.{step}",
                    "pilot_panel",
                    [prior or survey],
                    3,
                    **kw,
                    parent=prior,
                    step=step,
                    anchor=step in PARENTS,
                )
                if step in PARENTS and not demo:
                    for arm in FORK_ARMS:
                        for mode in (
                            ("short", "long", "validate")
                            if arm in ("R", "AA")
                            else ("short", "long")
                        ):
                            self.job(
                                f"{name}.fork.{step}.{arm}.{mode}",
                                "pilot_fork",
                                [prior or survey],
                                7,
                                **kw,
                                arm=arm,
                                mode=mode,
                                parent=prior,
                                step=step,
                            )
            else:
                keys = [k for k in self.issued if k.startswith(name + ".")]
                roots.append(
                    self.job(
                        name + ".root",
                        "assemble",
                        keys,
                        6,
                        **kw,
                        items=keys,
                        points=list(anchors),
                    )
                )
        if len(roots) != (1 if demo else len(PILOT)):
            return
        return self.job(
            d + ".lock",
            "lock",
            roots + [survey],
            6,
            domain=d,
            roots=roots,
            survey=survey,
            cap=cap,
            p_budget=budget,
            timing=timing,
        )

    def path(self, d, arm, seed, lock, priority):
        conf = self.read(lock)
        n = conf["N"]
        grid, L, limit = routing(conf, arm)
        path = f"{d}.{arm}.{seed}"
        kw = dict(domain=d, timing=self.q.payload(lock)["timing"], path=path, seed=seed)
        current = "0"
        parent = history = None
        t = attempts = adopted = rollbacks = 0
        rejected = set()
        dependency = lock
        available = 0
        events = []
        trials = []
        states = []
        shared = arm == "Single"

        def node(tag, kind, dependencies, **data):
            if shared and kind != "finish":
                key = f"{d}.Open.{seed}." + tag
                if key not in self.issued:
                    raise ValueError("missing common prefix")
                return key
            return self.job(
                path + "." + tag, kind, dependencies, priority, **kw, **data
            )

        def walk(lo, hi, base, rule, dep, redo=False):
            tag = ("redo" if redo else "train") + f".{hi}"
            return node(
                tag,
                "train",
                [base, dep],
                parent=base,
                start=lo,
                end=hi,
                arm=arm if arm not in ACTIVE else "R",
                rule=rule,
                horizon=n,
                scale=1.0,
                native_groups=min(6 * n, (conf.get("p_budget", 4352) + 3072) // 8)
                if arm == "DirectP"
                else 0,
                replay=redo,
            )

        # Recompute the current cursor from immutable results. No speculative jobs after a vote.
        while t < n:
            accepted = False
            previous = current
            before = None
            if t in grid and t >= available and attempts < limit:
                search = node(
                    f"audit.{t}",
                    "search",
                    [dependency, parent, history],
                    step=t,
                    parent=parent,
                    current=current,
                    variant=ACTIVE[arm],
                    screen=bool(conf.get("screen")),
                    history=history,
                    noise=conf["noise"],
                    branches=9 if arm == "Concentrated" else 3,
                )
                if not self.done(search):
                    return
                history = dependency = search
                events.append(search)
                rule = self.read(search)["candidate"]
                if rule and rule != current and (current, rule) not in rejected:
                    attempts += 1
                    params = dict(
                        step=t, parent=parent, current=current, candidate=rule
                    )
                    mode = "static" if arm == "Static" else "trial"
                    pair = []
                    for side in ("static",) if mode == "static" else ("old", "new"):
                        pair.append(
                            node(
                                f"branch.{t}.{side}",
                                "branch",
                                [search, parent],
                                **params,
                                side=side,
                                rule=rule if side == "new" else current,
                                arm="R",
                                scale=1.0,
                                start=t,
                                end=t + conf["h"],
                                stream=f"trial:{t}",
                            )
                        )
                    trials.extend(pair)
                    decision = node(
                        f"vote.{t}",
                        "vote",
                        pair,
                        branches=pair,
                        threshold=conf["threshold"],
                    )
                    if not self.done(decision):
                        return
                    accepted = self.read(decision)["accept"]
                    shared = False
                    events.append(decision)
                    dependency = decision
                    available = next_grid(t, conf["B"], L)
                    if accepted:
                        current = rule
                        before = node(
                            f"before.{t}", "baseline", [decision, parent], **params
                        )
                        if not self.done(before):
                            return
                        events.append(before)
                        dependency = before
                    else:
                        rejected.add((current, rule))
            following = next(
                (g for g in grid if g > t and g >= available and attempts < limit), n
            )
            end = min(n, t + L, following) if accepted else following
            # Separate the checkpoint interval from the proposal cadence.
            if not accepted:
                end = min(end, t + conf.get("save_span", 32))
            if arm == "R" and t < 16:
                end = min(end, 16)
            base = parent
            parent = walk(t, end, base, current, dependency)
            if not self.done(parent):
                return
            dependency = parent
            if accepted:
                monitor = node(
                    f"monitor.{end}",
                    "monitor",
                    [parent, before],
                    step=end,
                    parent=parent,
                    current=current,
                    prior=previous,
                    before=before,
                    anchor=t,
                    band_C=conf.get("band_C", 0.02),
                    band_Y=conf.get("band_Y", 0.02),
                )
                if not self.done(monitor):
                    return
                events.append(monitor)
                dependency = monitor
                if self.read(monitor)["rollback"]:
                    rejected.add((previous, current))
                    current = previous
                    rollbacks += 1
                    states.append(parent)
                    parent = walk(t, end, base, current, monitor, True)
                    if not self.done(parent):
                        return
                    dependency = parent
                else:
                    adopted += 1
            states.append(parent)
            t = end
        record = node(
            "complete",
            "finish",
            [dependency, parent],
            arm=arm,
            parent=parent,
            events=events,
            states=states,
            branches=trials,
            adopted=adopted,
            attempts=attempts,
            rollbacks=rollbacks,
            horizon=n,
            rule=current,
        )
        if self.done(record):
            return parent

    def cost(self, d, arm, seed, lock):
        """Freeze the extension using observed throughput, independent of outcomes."""
        key = f"{d}.{arm}.{seed}.complete"
        benchmark = f"{d}.Open.{seed}.complete"
        if not (self.done(key) and self.done(benchmark)):
            return
        n = self.read(lock)["N"]
        spent = self.read(key).get("elapsed_sum", 0.0)
        target = self.read(benchmark).get("elapsed_sum", 0.0)
        completed = self.q.payload(key)
        states = completed["states"]
        seconds = sum(self.read(k)["seconds"] for k in states)
        step = seconds / (n + self.read(key).get("extra_steps", 0))
        # At most one more horizon, with a ten percent margin for another restart.
        more = min(n, int(max(0.0, target - spent) * 0.9 / max(step, 1e-9)))
        name = f"{d}.Cost{arm}.{seed}"
        parent = completed["parent"]
        if more:
            parent = self.job(
                name + ".extend",
                "train",
                [key, benchmark, parent],
                33,
                domain=d,
                path=name,
                timing=self.q.payload(lock)["timing"],
                seed=seed,
                arm="R",
                rule=completed["rule"],
                start=n,
                end=n + more,
                scale=1.0,
                parent=parent,
            )
        record = self.job(
            name + ".complete",
            "expense",
            [key, benchmark, parent],
            33,
            parent=parent,
            target_seconds=target,
            spent_seconds=spent,
            extra_steps=more,
        )
        if self.done(record):
            return parent

    def mechanism(self, d, lock, seed):
        """Two prespecified V0 parents. No feedback to the live controller."""
        c = self.read(lock)
        timing = self.q.payload(lock)["timing"]
        for step in PARENTS:
            base = f"{d}.R.{seed}.train.{step}" if step else None
            if base and not self.done(base):
                continue
            kw = dict(domain=d, seed=seed, timing=timing, step=step)
            name = f"{d}.common.{seed}.{step}"
            reps = {"R": "0"}
            audits = []
            for variant in ("enhanced", "open", "text", "greedy"):
                a = self.job(
                    name + "." + variant,
                    "search",
                    [base, lock],
                    29,
                    **kw,
                    parent=base,
                    current="0",
                    history=None,
                    variant=variant,
                    noise=c["noise"],
                    branches=3,
                )
                audits.append(a)
                if self.done(a) and self.read(a)["candidate"]:
                    reps[variant] = self.read(a)["candidate"]
            if not all(map(self.done, audits)):
                continue
            labels = {}
            train = {}
            for label, rule in reps.items():
                if rule not in train:
                    arm = name + "." + label
                    short = self.job(
                        arm + ".short",
                        "fork_panel",
                        audits,
                        31,
                        **kw,
                        parent=base,
                        rule=rule,
                        h=c["h"],
                    )
                    long = self.job(
                        arm + ".long",
                        "train",
                        audits,
                        32,
                        **kw,
                        parent=base,
                        arm="R",
                        start=step,
                        end=step + 32,
                        stream=f"common-long:{step}",
                        rule=rule,
                        scale=1.0,
                    )
                    train[rule] = dict(short=short, long=long)
                labels[label] = train[rule]
            deps = [run["short"] for run in train.values()]
            self.job(
                name + ".predict",
                "predict",
                deps,
                34,
                **kw,
                labels=labels,
                h=c["h"],
                threshold=c["threshold"],
            )

    def score(self, d, paths, split, parents, timing, alt, external, *, seeds=SEEDS):
        target = split == "target"
        gate = "holdout." + d if target else "seal"
        if not self.done(gate):
            return
        prefix = f"{split}.{d}."
        n = 24 if target and d == "daily_life" else 32
        comparisons = []
        for change in [False, True] if alt and target else [False]:
            mode = "alt." if change else ""
            arms = {}
            reuse = {}
            for arm, line in paths.items():
                if change and arm not in ALT:
                    continue
                ids = []
                for seed, k in zip(seeds, line, strict=True):
                    identity = (seed, dump(self.read(k)["digest"]))
                    name = reuse.setdefault(identity, prefix + mode + f"{arm}.{seed}")
                    ids.append(
                        self.job(
                            name,
                            "eval",
                            [gate, k],
                            40,
                            domain=d,
                            alt=change,
                            split=split,
                            timing=timing,
                            n=n,
                            style="policy",
                            parent=k,
                            seed=seed,
                        )
                    )
                    if not change and target and arm in ALT:
                        for sys in external:
                            self.job(
                                f"external.{sys}.{d}.{arm}.{seed}",
                                "external",
                                [gate, k],
                                46,
                                domain=d,
                                seed=seed,
                                timing=timing,
                                parent=k,
                                arm=arm,
                                style="policy",
                                system=sys,
                            )
                arms[arm] = ids
            for style in STYLES:
                k = self.job(
                    prefix + mode + style,
                    "eval",
                    [gate],
                    40,
                    domain=d,
                    alt=change,
                    split=split,
                    timing=timing,
                    n=n,
                    style=style,
                    parent=None,
                )
                arms[style] = [k] * len(seeds)
                if target and not change:
                    for sys in external:
                        self.job(
                            f"external.{sys}.{d}.{style}",
                            "external",
                            [gate],
                            46,
                            domain=d,
                            timing=timing,
                            parent=None,
                            style=style,
                            system=sys,
                        )
            for left, right in [(a, "Open") for a in arms if a != "Open"] + [
                ("DirectP0", "DirectP"),
                ("R", "Soft"),
                ("R", "U"),
            ]:
                if left not in arms or right not in arms:
                    continue
                a, b = arms[left], arms[right]
                k = self.job(
                    f"compare.{split}.{d}.{mode}{left}.{right}",
                    "compare",
                    a + b,
                    45,
                    domain=d,
                    split=split,
                    seeds=list(seeds),
                    names=[left, right],
                    alt=change,
                    left=a,
                    right=b,
                    shared_seeds=sum(x == y for x, y in zip(a, b, strict=True)),
                )
                comparisons.append(k)
        if not target:
            for name in parents:
                labels = self.q.payload(name)["labels"]
                ids = {}
                for label, p in labels.items():
                    k = p["long"]
                    ids[label] = self.job(
                        "V." + k,
                        "eval",
                        [gate, k],
                        41,
                        domain=d,
                        split="V",
                        timing=timing,
                        n=n,
                        style="policy",
                        parent=k,
                        seed=self.q.payload(k)["seed"],
                    )
                self.job(
                    "V." + name + ".loss",
                    "loss",
                    [name, *ids.values()],
                    44,
                    predictions=name,
                    domain=d,
                    values=ids,
                )


def expand(
    q,
    *,
    scope="full",
    reserve=True,
    extra_worker=False,
    final=False,
    external=(),
    cap=256,
    p_budget=4352,
):
    if scope not in ("pilot", "full", "demo") or cap not in (32, 64, 128, 256):
        raise ValueError("invalid online protocol")
    g = Graph(q)
    demo = scope == "demo"
    boot = g.job("preflight", "preflight", [], 0)
    paths = {}
    common = {}
    locks = {}
    if g.done(boot) and g.read(boot)["passed"]:
        for d in DOMAINS[:1] if demo else DOMAINS:
            lock = g.pilot(d, cap, p_budget, demo)
            if not lock or not g.done(lock):
                continue
            locks[d] = lock
            if scope == "pilot" or not g.read(lock)["ready"]:
                continue
            paths[d] = {}
            arms = (
                ("Open", "Five", "Static")
                if demo
                else CORE + (EXTRA if reserve else ())
            )
            for i, arm in enumerate(arms):
                endpoints = [
                    g.path(
                        d,
                        arm,
                        s,
                        lock,
                        (
                            15
                            if arm
                            == (
                                "Static"
                                if g.read(lock)["default"] == "Static"
                                else "Open"
                            )
                            else 16 + int(i > 6) * 5 + int(i >= len(CORE)) * 10
                        ),
                    )
                    for s in (SEEDS[:1] if demo else SEEDS)
                ]
                if all(endpoints):
                    paths[d][arm] = endpoints
            if not demo:
                for arm in ("R", "Static"):
                    endpoints = [g.cost(d, arm, s, lock) for s in SEEDS]
                    if all(endpoints):
                        paths[d]["Cost" + arm] = endpoints
                for s in SEEDS[:2]:
                    g.mechanism(d, lock, s)
                common[d] = [
                    k
                    for k in g.issued
                    if k.startswith(d + ".") and k.endswith(".predict")
                ]
    if scope == "full" and len(locks) == len(DOMAINS):
        complete = (
            paths
            and all(len(v) == len(arms) + 2 for v in paths.values())
            and all(
                len(v) == len(PARENTS) * 2 and all(map(g.done, v))
                for v in common.values()
            )
        )
        if complete:
            roster = {
                d: sorted(
                    {k for l in paths[d].values() for k in l}
                    | {
                        x["long"]
                        for p in common[d]
                        for x in q.payload(p)["labels"].values()
                    }
                )
                for d in paths
            }
            required = [
                k
                for k, typ in g.issued.items()
                if typ in ("finish", "lock", "predict", "expense")
            ]
            seal = g.job(
                "seal",
                "seal",
                required + [k for line in roster.values() for k in line],
                35,
                roster=roster,
                controllers=required,
            )
            if g.done(seal):
                for d in paths:
                    timing = q.payload(locks[d])["timing"]
                    g.score(d, paths[d], "V", common[d], timing, False, ())
                    for seed in SEEDS:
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
                    if final:
                        g.job("holdout." + d, "holdout", [seal], 36, domain=d)
                        g.score(
                            d, paths[d], "target", [], timing, extra_worker, external
                        )
                ready = not final or all(g.done("holdout." + d) for d in paths)
                must = [
                    k
                    for k, typ in g.issued.items()
                    if typ
                    in ("eval", "loss", "compare", "external", "holdout", "explain")
                ]
                if ready and must and all(map(g.done, must)):
                    g.job(
                        "release",
                        "release",
                        must,
                        48,
                        required=must,
                        source_only=not final,
                    )
        if not paths:
            g.job("incomplete", "gap", list(locks.values()), 80, missing=2)
    if (
        scope != "demo"
        and not g.pending
        and not any(x in ("running", "pending") for x in g.snapshot.values())
    ):
        missing = [k for k, v in g.snapshot.items() if v in ("skipped", "failed")]
        if missing or (scope == "full" and not g.done("release")):
            g.job("incomplete", "gap", [], 80, missing=max(1, len(missing)))
    g.flush()
