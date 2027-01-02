"""Frozen design. Outcomes from the target fold cannot enter inference inputs."""

from collections import Counter, defaultdict
from functools import lru_cache
import math

from g09.store import check, digest, pack
from g10.programs import Ask
from vs.rollout import nonce
from . import candidates as gen, panel, policies as sel

SOURCES = ("S", "W", "R", "U", "PF", "PD", "TF", "TD")
DONOR = dict(zip(SOURCES, ("U", "R", "W", "S", "PD", "PF", "TD", "TF")))
FOLDS = tuple(s + str(k) for s in SOURCES for k in range(4))
FIXED = tuple(panel.ARMS)
OPEN = tuple(prefix + m for prefix in ("gen_", "x_") for m in gen.CANDIDATES)
ACTIONS = FIXED + OPEN + ("draw",)
CHOICES = tuple("sel_" + m for m in sel.METHODS) + (
    "coin",
    "risk50",
    "gain50",
    "matched",
)
METHODS = ACTIONS + CHOICES
STAGES = ("reference", "draft", "trial", "freeze", "choose", "wave1", "wave2")
COST = ("calls", "prompt", "generated", "cut")
CHECK = ("ok", "bad", "risk", "wrisk", "score")
TRIALS = 2
WAVES = (3, 4)

# Identical for all model sizes. No selection by observed performance.
CASES = {x["case"]: x for x in panel.cases()}


def folds():
    out = {}
    for s in SOURCES:
        fs = sorted(
            {v["family"] for v in CASES.values() if v["src"] == s},
            key=lambda x: nonce("G11-fold", s, x),
        )
        check(len(fs) >= 4 and len(fs) % 4 == 0, "family count")
        for i, f in enumerate(fs):
            check(f not in out, "overlap")
            out[f] = s + str(i % 4)
    return out


ASSIGN = folds()
FOLD = {k: ASSIGN[v["family"]] for k, v in CASES.items()}
GROUPS = {b: sorted(k for k in CASES if FOLD[k] == b) for b in FOLDS}


def split(b):
    def ids(i):
        return GROUPS[b[:-1] + str((int(b[-1]) + i) % 4)]

    return ids(1), ids(2) + ids(3), ids(0)


def donor(b):
    return DONOR[b[:-1]] + b[-1]


@lru_cache(maxsize=None)
def text(k):
    return panel.visible(CASES[k])


def setup():
    info = panel.prepare()
    texts = defaultdict(set)
    for k in CASES:
        check(
            text(k).strip() and set(panel.hints(CASES[k])) == set(FIXED),
            "bad public view",
        )
        texts[(CASES[k]["src"], text(k))].add(FOLD[k])
    check(all(len(v) == 1 for v in texts.values()), "identical text across folds")
    check(len(CASES) == 1560 and len(ASSIGN) == 80, "panel mismatch")
    return digest(pack([info, [(k, text(k), FOLD[k]) for k in CASES]]))


def ordered(keys):
    # Keep slow native tasks off the last node's critical path.
    return sorted(
        keys, key=lambda k: (len(CASES[k]["src"]) != 2, nonce("G11-order", k))
    )


def choose_jobs():
    jobs = []
    for b in FOLDS:
        train, extra, test = split(b)
        # Each student sees only decisions made by that fold’s teacher.
        keys = test + train + extra
        unique = {}
        for k in keys:
            unique.setdefault(text(k), []).append(k)
        for group in unique.values():
            jobs.append([b, group])
    return sorted(jobs, key=lambda j: nonce("G11-vote", j[0], j[1][0]))


def trial_jobs():
    return [[b, k, t] for b in FOLDS for k in split(b)[1] for t in range(TRIALS)]


def first(size):
    return dict(stage="reference", size=size), [
        [k, t] for k in ordered(CASES) for t in range(TRIALS)
    ]


def seed(b):
    return nonce("G11-fit", 11, b)


def choice_subset(rows):
    return [{k: r[k] for k in ("text", "d", "r")} for r in rows]


def examples(ctx, b):
    train, extra, _ = split(b)
    dev = [dict(ctx["ref"][k], text=text(k)) for k in train]
    challenge = [dict(ctx["ref"][k], text=text(k), a=ctx["trial"][b][k]) for k in extra]
    return dev, challenge


def plans(ctx, k):
    hints = panel.hints(CASES[k])
    for prefix, b in (("gen_", FOLD[k]), ("x_", donor(FOLD[k]))):
        hints.update({prefix + m: ctx["hints"][b][m] for m in gen.CANDIDATES})
    return hints


def blocks(ctx):
    """Each unique hint is executed once per case/stream. draw gets an independent seed."""
    jobs = []
    aliases = {}
    for k in ordered(CASES):
        hints = plans(ctx, k)
        seen = {}
        aliases[k] = {a: seen.setdefault(hints[a], a) for a in ACTIONS[:-1]}
        names = list(seen.values())
        width = 3 if len(CASES[k]["src"]) == 2 else 12
        for i in range(0, len(names), width):
            jobs.append([k, names[i : i + width], i == 0])
    ctx["alias"] = aliases
    return jobs


def validate(m, src):
    check(
        set(m) == set(CHECK)
        and all(type(x) in (float, int) and 0 <= x <= 1 for x in m.values()),
        "invalid outcome",
    )
    check(all(m[k] in (0, 1) for k in CHECK[:-1]), "nonbinary outcome")
    check(
        not (m["ok"] and (m["bad"] or m["risk"])) and m["wrisk"] <= m["risk"],
        "unsafe ok",
    )
    if src not in ("S", "PF", "PD"):
        check(not (m["risk"] or m["wrisk"]), "unexpected risk")
    return m


def execute(ctx, job, models):
    st = ctx["stage"]
    team = "44" if ctx["size"] == "4" else "99"
    check(
        models.small is models.large and models.large is not None,
        "mixed or missing model",
    )
    if st == "reference":
        k, t = job
        rows, cost = panel.execute(CASES[k], team, t, models)
        check(set(rows) == set(FIXED), "reference")
        return {
            a.lower(): validate(r, CASES[k]["src"])["ok"] for a, r in rows.items()
        }, cost
    if st == "trial":
        b, k, t = job
        rows, cost = panel.execute(CASES[k], team, t, models, {"a": ctx["draft"][b]})
        return validate(rows["a"], CASES[k]["src"])["ok"], cost
    if st in ("draft", "freeze", "choose"):
        ask = Ask(models, science=True)
        if st == "draft":
            b = job
            dev = [dict(ctx["ref"][k], text=text(k)) for k in split(b)[0]]
            return gen.draft(dev, ask, seed(b)), ask.cost
        if st == "freeze":
            b = job
            dev, challenge = examples(ctx, b)
            stat = {}
            hints = gen.build(
                dev, challenge, ask, seed(b), initial=ctx["draft"][b], audit=stat
            )
            check(
                set(hints) == set(gen.CANDIDATES)
                and hints["initial"] == ctx["draft"][b],
                "hints",
            )
            selector = sel.fit(
                choice_subset(dev), choice_subset(challenge), ask, seed(b)
            )
            return dict(hints=hints, selector=selector, audit=stat), ask.cost
        b, group = job
        model = ctx["selectors"][b]
        x = text(group[0])
        preds = sel.predict(model, x, ask, seed(b))
        check(
            set(preds) == set(sel.METHODS) and set(preds.values()) <= {0, 1, -1},
            "votes",
        )
        return dict(votes=preds, scores=sel.scores(model, x)), ask.cost

    check(st in ("wave1", "wave2"), "unknown stage")
    k, arms, draw = job
    stream = WAVES[int(st[-1]) - 1]
    h = plans(ctx, k)
    m, cost = panel.execute(CASES[k], team, stream, models, {a: h[a] for a in arms})
    check(set(m) == set(arms), "arm keys")
    if draw:
        second, c2 = panel.execute(
            CASES[k], team, stream + 100, models, {"draw": h["D"]}
        )
        m.update(second)
        for field in COST:
            cost[field] += c2[field]
    return {a: validate(v, CASES[k]["src"]) for a, v in m.items()}, cost


def half(score, weights=None):
    # At the budget boundary, tied requests receive equal probability.
    check(score and all(math.isfinite(x) for x in score.values()), "ranking")
    w = weights if weights is not None else dict.fromkeys(score, 1.0)
    by_value = defaultdict(list)
    for k, v in score.items():
        by_value[v].append(w[k])
    left = math.fsum(w.values()) / 2
    prob = {}
    for v in sorted(by_value, reverse=True):
        mass = math.fsum(by_value[v])
        check(mass > 0, "ranking weight")
        prob[v] = min(1.0, max(0.0, left / mass))
        left -= mass
    return {k: prob[v] for k, v in score.items()}


def choices(jobs, results):
    out, teachers = {}, {str(i): {} for i in range(4)}
    raw = defaultdict(dict)
    for (b, group), v in zip(jobs, results, strict=True):
        for k in group:
            if FOLD[k] == b:
                check(k not in raw[b], "duplicate choice")
                raw[b][k] = v
            else:
                check(
                    FOLD[k][:-1] == b[:-1] and k not in teachers[b[-1]],
                    "teacher overlap",
                )
                teachers[b[-1]][k] = {
                    key: "DR?"[v["votes"][a]]
                    for key, a in (
                        ("static", "draft"),
                        ("five", "five"),
                        ("open", "rev"),
                    )
                }
    for b in FOLDS:
        check(set(raw[b]) == set(GROUPS[b]), "missing votes")
    # Only the matched random expectation uses the observed source-wide switch rate.
    # Use the very same family weights as report.render, including uneven TF families.
    for src in SOURCES:
        vals = {k: v for b in FOLDS if b[:-1] == src for k, v in raw[b].items()}
        counts = Counter(CASES[k]["family"] for k in vals)
        weights = {k: 1 / counts[CASES[k]["family"]] for k in vals}
        rank = {s: {} for s in ("risk", "gain")}
        for b in FOLDS:
            if b[:-1] != src:
                continue
            for s in rank:
                rank[s].update(
                    half(
                        {k: w["scores"][s] for k, w in raw[b].items()},
                        {k: weights[k] for k in raw[b]},
                    )
                )
        rate = math.fsum(
            weights[k] for k, w in vals.items() if w["votes"]["rev"] == 1
        ) / len(counts)
        for k, w in vals.items():
            out[k] = dict(
                {"sel_" + a: x for a, x in w["votes"].items()},
                coin=0.5,
                risk50=rank["risk"][k],
                gain50=rank["gain"][k],
                matched=rate,
            )
    for fold in teachers:
        check(
            set(teachers[fold]) == {k for k in CASES if FOLD[k][-1] != fold},
            "training membership",
        )
    return out, teachers


def blend(d, r, p):
    check(p == -1 or 0 <= p <= 1, "choice range")
    if p <= 0:
        return d
    if p == 1:
        return r
    return {a: (1 - p) * d[a] + p * r[a] for a in d}


def observed(ctx, jobs, results):
    stream = WAVES[int(ctx["stage"][-1]) - 1]
    scores = defaultdict(dict)
    for (k, names, draw), v in zip(jobs, results, strict=True):
        check(
            set(v) == set(names + ["draw"] * draw) and not scores[k].keys() & v.keys(),
            "repeated arm",
        )
        scores[k].update(v)
    check(set(scores) == set(CASES), "incomplete wave")
    out = []
    for k, c in CASES.items():
        m = scores[k]
        arms = {a: m[v] for a, v in ctx["alias"][k].items()}
        arms["draw"] = m["draw"]
        choices_k = ctx["choices"][k]
        arms.update({a: blend(m["D"], m["R"], p) for a, p in choices_k.items()})
        check(set(arms) == set(METHODS), "missing arm")
        out.append(dict(**c, stream=stream, arms=arms, choices=choices_k))
    return out
