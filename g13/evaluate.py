"""Target-isolated rule discovery, frozen ablations and actual policy execution."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from g10.programs import Ask
from g11 import panel, policies
from vs.rollout import nonce
from . import plan as q, scientist, episodes


def ordered(items, fn):
    # Each case owns its world, trace and cache. Only the inference pool is shared.
    with ThreadPoolExecutor(max_workers=16) as pool:
        return list(pool.map(fn, items))


def execute(k, size, t, models, notes):
    # A fresh trace per arm prevents any feedback crossing policies.
    pool = {}
    cost = Counter()
    for hint in dict.fromkeys(notes.values()):
        trace = episodes._Trace(q.src(k), models.actor.generate, models.worker.generate)
        team = SimpleNamespace(small=trace, large=trace)
        rows, counts = panel.execute(q.p.CASES[k], size + size, t, team, {"single": hint})
        cost.update(counts)
        row = q.p.validate(rows["single"], q.src(k))
        pool[hint] = [row[field] for field in q.p.CHECK]
    return {name: pool[hint] for name, hint in notes.items()}, cost


def fit(source, size, fold, models):
    dev, challenge = q.examples(source, fold)
    seed = nonce("G13-fit", q.SEED, source, fold)
    ask = Ask(models, science=True)
    expense = Counter()

    def observe(keys, trial=None):
        result = []
        for k in keys:
            hints = {"d": "", "r": panel.hints(q.p.CASES[k])["R"]}
            if trial is not None:
                hints["a"] = trial
            totals = Counter()
            for t in (100, 101):
                rows, cost = execute(k, size, t, models, hints)
                expense.update(cost)
                totals.update({name: r[0] for name, r in rows.items()})
            result.append(dict(text=q.p.text(k), **{name: totals[name] / 2 for name in hints}))
        return result

    discovery = observe(dev)
    first = scientist.draft(discovery, ask, seed)
    evidence = observe(challenge, first)
    audit = {}
    proposals = scientist.build(discovery, evidence, ask, seed, initial=first, audit=audit)
    expense.update(ask.cost)
    return dict(initial=first, policies=proposals, audit=audit), expense


def pick(public, hint, models, source, fold):
    if not hint:
        return "D", {}
    ask = Ask(models)
    query = policies._public(public, 3072)
    decision = policies._pick(
        ask,
        "Interpret the coordinator advice as a choice between D and R. "
        "Use R only when an extra check is warranted for the public request.",
        dict(advice=hint, request=query),
        nonce("G13-pick", q.SEED, source, fold, query),
    )
    return decision, ask.cost


def base(size, fold, models):
    # Only public requests and paired development outcomes enter proposal generation.
    total = Counter()
    learned = {}
    for s, (bank, cost) in zip(
        q.p.SOURCES, ordered(q.p.SOURCES, lambda s: fit(s, size, fold, models)), strict=True
    ):
        learned[s] = bank
        total.update(cost)
    keys = q.test_keys(fold)
    queries = list(dict.fromkeys((q.src(k), q.p.text(k)) for k in keys))

    def select(item):
        s, public = item
        cache = {}
        decisions = {}
        calls = Counter()
        for method, h in learned[s]["policies"].items():
            if h not in cache:
                choice, cost = pick(public, h, models, s, fold)
                cache[h] = choice
                calls.update(cost)
            decisions[method] = cache[h]
        return decisions, calls

    decisions = {}
    for item, (result, cost) in zip(queries, ordered(queries, select), strict=True):
        decisions[item] = result
        total.update(cost)
    counts = {}
    for m in q.CANDIDATES:
        counts[m] = {}
        for s, lib in learned.items():
            a, b = lib["initial"], lib["policies"][m]
            selections = [decisions[s, q.p.text(k)][m] for k in keys if q.src(k) == s]
            counts[m][s] = [
                int(bool(a)),
                int(bool(b)),
                int(bool(a and b and a != b)),
                selections.count("?"),
                selections.count("R"),
            ]

    def test(k):
        s = q.src(k)
        hints = {
            "main": "",
            "review": panel.hints(q.p.CASES[k])["R"],
            "draft": learned[s]["initial"],
            **learned[s]["audit"]["controls"],
        }
        for m in q.CANDIDATES:
            hints["revised_" + m] = learned[s]["policies"][m]
            hints["x_" + m] = learned[q.p.DONOR[s]]["policies"][m]
        results = []
        for t in q.STREAMS:
            rows, cost = execute(k, size, t, models, hints)
            for m, choice in decisions[s, q.p.text(k)].items():
                rows["pick_" + m] = rows["review" if choice == "R" else "main"]
            results.append((rows, cost))
        return results

    views = {}
    for results in ordered(keys, test):
        for rows, cost in results:
            total.update(cost)
            for tag, r in rows.items():
                views.setdefault(tag, []).append(r)
    controls = {}
    for source, bank in learned.items():
        a = bank["audit"]
        controls[source] = [
            int(bool(a["misaligned"])),
            a["misaligned"],
            a["changed_rule"],
            *(int(bool(a["controls"][k])) for k in ("rewrite", "five", "mismatch")),
            a["opposite_pairs"],
            a["forecast_bad"],
            a["forecast_disagreements"],
            a["abstract_bad"],
        ]
    return dict(views=views, cost=dict(total), learned=learned, counts=counts, controls=controls)


def hints_for(m, reference):
    return {s: bank["policies"][m] for s, bank in reference["learned"].items()}


def trained(size, fold, models, hints):
    def test(k):
        notes = {"main": hints.get(q.src(k), "")}
        if hints:
            notes["bare"] = ""
        return [execute(k, size, t, models, notes) for t in q.STREAMS]

    total = Counter()
    views = {}
    for results in ordered(q.test_keys(fold), test):
        for rows, cost in results:
            total.update(cost)
            for tag, r in rows.items():
                views.setdefault(tag, []).append(r)
    return dict(views=views, cost=dict(total))


def attach(result, m, reference):
    result["rules"] = reference["counts"][m]
    for v in ("draft", "revised", "x", "pick"):
        result["views"][v] = reference["views"][v if v == "draft" else v + "_" + m]
    return result
