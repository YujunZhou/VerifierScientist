"""Same source split, same training streams and terminal objective across arms."""

from collections import Counter
from functools import lru_cache
from g11 import protocol as p, panel
from g09.store import check
from vs.rollout import nonce
from .scientist import CANDIDATES

BASE = ("base", "grpo", "g2po", "ocsd", "procredit")
METHODS = BASE + CANDIDATES
SIZES = ("4", "9")
GROUP, BATCH, RANKS, SEED = 4, 12, 4, 11
# Each non-target partition gets the same source-specific quota.
QUOTAS = dict(S=12, W=48, R=32, U=16, PF=1, PD=1, TF=6, TD=2)
STEPS = 3 * (sum(QUOTAS.values()) + 10) // BATCH
STREAMS = (0, 1)


def src(k):
    return p.CASES[k]["src"]


def name(size, fold, method):
    return f"{size}-{fold}-{method}"


def jobs():
    result = []
    for f in range(4):
        for m in METHODS:
            for s in SIZES:
                needs = [name(s, 0, m)] if f else []
                if m in CANDIDATES:
                    needs.extend([name(s, f, "base"), name(s, f, "grpo")])
                result.append(dict(id=name(s, f, m), size=s, fold=f, method=m, needs=needs))
    return result


@lru_cache(maxsize=None)
def partition(source, fold, relative):
    group = source + str((fold + relative) % 4)
    items = p.GROUPS[group]
    if relative == 0 or len(source) == 2:
        return tuple(items)
    # Sample whole object clusters whenever possible. In W/R, group by workflow
    # and object to keep opposite hidden states in the sample.
    if source in ("W", "R"):
        by_family = {}
        for k in items:
            _, family, (flow, obj, state) = panel._resolve(p.CASES[k])
            by_family.setdefault(family, {}).setdefault(obj, []).append(k)
        items = [
            k
            for family, buckets in by_family.items()
            for k in buckets[min(buckets, key=lambda o: nonce("g13-obj", SEED, fold, family, o))]
        ]
    selected = sorted(items, key=lambda k: nonce("g13-keys", SEED, fold, k))[: QUOTAS[source]]
    check(len(selected) == QUOTAS[source], "training coverage")
    return tuple(selected)


def test_keys(fold):
    return tuple(k for s in p.SOURCES for k in partition(s, fold, 0))


def schedule(fold):
    items = [k for s in p.SOURCES for i in (1, 2, 3) for k in partition(s, fold, i)]
    # Folds have unequal native family sizes. Cycle them for 60 training slots.
    native = sorted((k for k in items if len(src(k)) == 2), key=lambda k: nonce("native", fold, k))
    rows = [(k, 0) for k in items if len(src(k)) == 1]
    rows.extend((native[i % len(native)], i // len(native)) for i in range(60))
    rows.sort(key=lambda row: nonce("g13-order", SEED, fold, *row))
    check(len(rows) == STEPS * BATCH, "bad schedule")
    return [k for k, _ in rows]


def examples(source, fold):
    return tuple(partition(source, fold, i)[:8] for i in (1, 2))


def audit():
    covered = Counter()
    for f in range(4):
        dev = set(schedule(f))
        test = set(test_keys(f))
        check(not test & dev and len(test) >= 380, "fold intersection")
        check(
            not {p.CASES[k]["family"] for k in dev} & {p.CASES[k]["family"] for k in test},
            "family intersection",
        )
        for s in p.SOURCES:
            a, b = examples(s, f)
            check(a and b and not set(a) & set(b) and (set(a) | set(b)) <= dev, "challenge")
        covered.update(test)
    check(covered == Counter(p.CASES.keys()), "missing evaluation cases")
    return dict(
        cases=len(covered),
        families=len(p.ASSIGN),
        sizes=SIZES,
        jobs=len(jobs()),
        methods=METHODS,
        max_trains=72,
        steps=STEPS,
        prompts=BATCH * STEPS,
        rollouts=BATCH * STEPS * GROUP,
        eval_streams=STREAMS,
    )


def scope(env):
    """Only the prepare process chooses the immutable subset, including prerequisites."""

    def select(key, allowed):
        opts = env.get(key, ",".join(allowed)).split(",")
        check(
            len(set(opts)) == len(opts) and set(opts) <= set(allowed), "unknown or repeated " + key
        )
        return [m for m in allowed if m in opts]

    sizes = select("G13_SIZES", SIZES)
    methods = select("G13_METHODS", METHODS)
    if set(methods).intersection(CANDIDATES):
        methods = [m for m in METHODS if m in methods or m in ("base", "grpo")]
    return {"sizes": sizes, "methods": methods}


def selected(meta):
    if "scope" not in meta:
        return jobs()
    spec = meta["scope"]
    check(
        scope(dict(G13_SIZES=",".join(spec["sizes"]), G13_METHODS=",".join(spec["methods"])))
        == spec,
        "bad scope",
    )
    return [j for j in jobs() if j["size"] in spec["sizes"] and j["method"] in spec["methods"]]


def preview(env):
    spec = scope(env)
    todo = selected({"scope": spec})
    n = sum(j["method"] != "base" for j in todo)
    return dict(
        audit(),
        **spec,
        jobs=len(todo),
        max_trains=n,
        ready=sum(not j["needs"] for j in todo),
        max_train_rollouts=n * STEPS * BATCH * GROUP,
        main_positions=len(p.CASES) * len(STREAMS) * len(spec["sizes"]) * len(spec["methods"]),
    )
