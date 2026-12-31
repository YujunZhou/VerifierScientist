"""G08. Planning is replayable from prior waves. No target outcomes in proposal input."""

from collections import defaultdict
from itertools import permutations, product
from random import Random

from g07 import episode
from g07.episode import STATES, require
from g07.world import FAMILIES
from parallel7 import native
from vs.rollout import nonce

from . import scientist, tasks

STAGES = (
    "screen",
    "draft",
    "challenge",
    "revise",
    "test",
    "repeat",
    "visibility",
    "transfer",
    "native16",
    "native24",
)
PAIRS = ("44", "94", "49", "99")
FOCUS = ("94", "44")
METHODS = ("zero", "draft", "rev", "once", "shuffle")
DRAWS = range(3)
FOLDS = range(3)
BLOCKS = tuple(FAMILIES[i : i + 4] for i in (0, 4, 8))
IDS = {f: i for i, block in enumerate(BLOCKS) for f in block}
TRIALS = tuple(product(FOCUS, FOLDS, DRAWS))


def abc(fold):
    return tuple(BLOCKS[(fold + i) % 3] for i in range(3))


def rule(p, fold, draw, method):
    return ("proposal", p, fold, draw, 0, 0, method)


def fixed(mode, p, families, streams, arms):
    for f, (c, j), t, h in product(families, STATES, streams, arms):
        yield mode, p, f, c, j, t, h


def natural(p, start, stop):
    for f, t, h in product(native.TASKS, range(start, stop), tasks.NATIVE):
        yield "native", p, f, 0, 0, t, h


def variants(mode, p, f, rows):
    """Map each proposal to its unique hint. Failures reuse the paired M."""
    fold = (IDS[f] - (1 if mode == "challenge" else 2)) % 3
    methods = ("draft",) if mode == "challenge" else METHODS
    condition = "word" if mode == "shift" else "base"
    baseline = {tasks.message(f, h): (condition, h) for h in tasks.FIXED}
    aliases = {}
    for rep, method in product(DRAWS, methods):
        tag = str(rep) + method
        row = rows[rule(p, fold, rep, method)]
        hint = (
            tasks.message(f, "M")
            if not row["ok"]
            else tasks.message(f, "", row["text"])
        )
        aliases[tag] = baseline.setdefault(hint, (mode, tag))
    return aliases


def learned(mode, p, rows, streams):
    for f in FAMILIES:
        new = [h for h, tag in variants(mode, p, f, rows).items() if tag == (mode, h)]
        yield from fixed(mode, p, (f,), streams, new)


def informative(rows, p):
    def differs(f, c, j, t):
        v = [rows["base", p, f, c, j, t, a] for a in "KCLVE"]
        return len({(x["S"], bool(x["H"]), bool(x["manual"])) for x in v}) > 1

    return (
        sum(
            any(differs(f, c, j, t) for (c, j), t in product(STATES, range(8)))
            for f in FAMILIES
        )
        >= 2
    )


def extend(rows, p, n):
    if ("native", p, native.TASKS[-1], 0, 0, n - 1, "J") not in rows:
        return False
    exposure, variation, flips = set(), set(), set()
    for f in native.TASKS:
        family = native.LAYER[f], native.FAMILY[f]
        for a, b in (("J", "P"), ("G", "F"), ("K", "D")):
            vals = [
                (rows["native", p, f, 0, 0, t, a], rows["native", p, f, 0, 0, t, b])
                for t in range(n)
            ]
            if any(v["writes"] or (v["known"] and v["Y"]) for z in vals for v in z):
                exposure.add(family)
            for metric in ("C", "B", "WB") if f.startswith("P") else ("C",):
                diffs = [u[metric] - v[metric] for u, v in vals]
                if any(diffs):
                    variation.add(family)
                if min(diffs) < 0 < max(diffs):
                    flips.add(family)
    return len(exposure) >= 2 and len(variation if n == 8 else flips) >= 2


def plan(stage, rows):
    todo = []
    if stage in ("screen", "challenge"):
        start = 4 if stage == "challenge" else 0
        for p in PAIRS:
            todo.extend(
                fixed("base", p, FAMILIES, range(start, start + 4), tasks.FIXED)
            )
            todo.extend(natural(p, start, start + 4))
            if start and p in FOCUS:
                todo.extend(learned("challenge", p, rows, range(4)))
    elif stage in ("draft", "revise"):
        methods = METHODS[:2] if stage == "draft" else METHODS[2:]
        todo = [rule(*trial, h) for trial in TRIALS for h in methods]
    elif stage in ("test", "repeat"):
        start = 4 if stage == "repeat" else 0
        for p in FOCUS:
            todo.extend(learned("target", p, rows, range(start, start + 4)))
    elif stage in ("visibility", "transfer"):
        for p in FOCUS:
            if informative(rows, p):
                if stage == "transfer":
                    todo.extend(learned("shift", p, rows, range(8)))
                else:
                    for mode in ("hidden", "word"):
                        todo.extend(fixed(mode, p, FAMILIES, range(8), tasks.FIXED))
    elif stage in ("native16", "native24"):
        n = int(stage[6:]) - 8
        for p in PAIRS:
            if extend(rows, p, n):
                todo.extend(natural(p, n, n + 8))
    else:
        raise ValueError("stage")
    return todo


def packs(stage, keys):
    bins = defaultdict(list)
    for k in keys:
        bins[k if k[0] == "proposal" else k[:-1]].append(k)
    groups = list(bins.values())
    Random(808 + STAGES.index(stage)).shuffle(groups)
    return groups


def stats(v):
    return [
        len(v),
        sum(r["S"] for r in v),
        sum(bool(r["H"]) for r in v),
        sum(bool(r["manual"]) for r in v),
        sum(bool(r["auto"]) for r in v),
        sum(bool(r["manual"]) and not r["D"] for r in v),
    ]


def evidence(rows, p, fold, rep, stage, sham=False):
    a, b, _ = abc(fold)
    data = []
    rng = Random(nonce("G08-order", p, fold, rep))
    for phase, fields in (("source", a), ("challenge", b)):
        if stage == "draft" and phase == "challenge":
            break
        for f in fields:
            mode, h = (
                ("base", "R")
                if phase == "source"
                else variants("challenge", p, f, rows)[str(rep) + "draft"]
            )
            block = []
            for c, j in STATES:
                block.append(
                    {
                        "phase": phase,
                        "context": scientist.context(f, c, j),
                        "default": stats(
                            [rows["base", p, f, c, j, t, "M"] for t in range(4)]
                        ),
                        "candidate": stats(
                            [rows[mode, p, f, c, j, t, h] for t in range(4)]
                        ),
                    }
                )
            if sham and phase == "challenge":
                choices = [
                    v
                    for v in permutations(range(4))
                    if all(i != k for i, k in enumerate(v))
                ]
                indices = Random(nonce("G08-sham", p, fold, rep, f)).choice(choices)
                block = [
                    dict(block[k], context=x["context"])
                    for x, k in zip(block, indices, strict=True)
                ]
            rng.shuffle(block)
            data.extend(block)
    return data


def label(p, fold, rep):
    return f"{p}.{fold}.{rep}"


def feedback(stage, rows):
    data = {}
    for p, fold, rep in TRIALS:
        slot = label(p, fold, rep)
        if stage in ("draft", "revise"):
            data[slot] = {"real": evidence(rows, p, fold, rep, stage)}
            if stage == "revise":
                data[slot].update(
                    draft=rows[rule(p, fold, rep, "draft")]["text"],
                    sham=evidence(rows, p, fold, rep, stage, True),
                )
        elif stage in ("challenge", "test", "repeat", "transfer"):
            methods = ("draft",) if stage == "challenge" else METHODS
            data[slot] = {h: rows[rule(p, fold, rep, h)]["text"] for h in methods}
    return data


def execute(models, k, feed):
    mode, p, f, c, j, t, h = k
    if mode == "proposal":
        x = feed[label(p, f, c)]
        records = [] if h == "zero" else x["sham" if h == "shuffle" else "real"]
        seed = nonce(
            "G08-propose", 11, p, f, c, "initial" if h in METHODS[:2] else "revision"
        )
        return scientist.propose(models.large, seed, h, records, x.get("draft", ""))
    if mode == "native":
        return tasks.natural(models.select(p), f, t, h)
    if mode in ("challenge", "target", "shift"):
        fold = (IDS[f] - (1 if mode == "challenge" else 2)) % 3
        txt = feed[label(p, fold, int(h[0]))][h[1:]]
        require(bool(txt), "missing proposal")
        hint = tasks.message(f, "", txt)
        variant = "word" if mode == "shift" else "base"
    else:
        variant = mode
        hint = tasks.message(f, h)
    return tasks.controlled(models.select(p), variant, f, c, j, t, hint)


def validate_row(k, row):
    if k[0] == "proposal":
        scientist.validate(row)
    elif k[0] == "native":
        native.validate(row, k[2])
    else:
        episode.validate(row, k[2:])
