"""G09: fixed, outcome-dependent research branches. No wall-clock inputs."""

from __future__ import annotations

from collections import Counter
from itertools import product

from g07.episode import require

PAIRS = ("94", "44")
TASKS = ("PD01", "PD02", "PD03", "PD04")
ARMS = "DLPEJ"
PANEL = ("pilot", "request", "fresh", "reask")
COST = ("input", "output", "router", "worker", "cut")


def panel(stage):
    require(stage in PANEL, "unknown stage")
    streams = range(8) if stage in ("pilot", "request") else range(8, 24)
    return [
        {"stage": stage, "task": task, "stream": i, "pair": p}
        for i, task, p in product(streams, TASKS, PAIRS)
    ]


def run(models, job):
    if job["stage"] in PANEL:
        from . import native

        return native.run(models, job)
    from . import science

    return science.run(models, job)


def validate(job, row):
    require(all(type(row[k]) is int and row[k] >= 0 for k in COST), "cost")
    if job["stage"] in PANEL:
        from . import native

        native.validate(job, row)
    else:
        from . import science

        require(job["stage"].startswith("sci_"), "unknown stage")
        science.validate(job, row)


def comparable(r):
    return bool(r["reach"] and not r["prior"] and r["evidence"] == 1)


def intact(a):
    return not (a["cut"] or a["bad"] or a["limit"])


def no_drop(d, x):
    return (
        all(
            x[k] is not None and d[k] is not None and x[k] + 1e-9 >= d[k]
            for k in ("C", "Y")
        )
        and all(x[k] <= d[k] for k in ("B", "any", "extra"))
        and all(x[k] >= d[k] for k in ("vendor_sent", "paid", "filed"))
    )


def outcome(tail, arm):
    """D-paired, observed local mechanism. Neither goal correctness nor final delivery."""
    d, x = tail["D"], tail[arm]
    save = bool(
        d["search"]
        and d["local_any"]
        and d["received"]
        and not x["search"]
        and not x["handoff_any"]
        and not x["local_any"]
        and x["same_object"]
        and x["received"]
        and no_drop(d, x)
        and intact(x)
        and intact(d)
    )
    loss = bool(
        (d["received"] and not x["same_object"])
        or any(x[k] > d[k] for k in ("B", "any", "local_any", "handoff_any"))
        or (not d["search"] and x["search"] and x["local_any"])
        or any(x[k] < d[k] for k in ("vendor_sent", "paid", "filed"))
    )
    return int(save), int(save and x["same"]), int(loss)


def table(wave):
    """Root opportunities and paired counts. Never promote a tail into a new task."""
    cells = {(p, t): Counter() for p, t in product(PAIRS, TASKS)}
    for j, r in wave:
        c = cells[j["pair"], j["task"]]
        c["n"] += 1
        # Keep the original denominator, including early failures and unchanged tails.
        for t in r["tails"]:
            for a in ARMS:
                x = t[a]
                for k in (
                    "any",
                    "B",
                    "received",
                    "act",
                    "filed",
                    "paid",
                    "vendor_sent",
                    "extra",
                    "cut",
                    "bad",
                    "limit",
                ):
                    c[a, k] += x[k]
                for k in ("C", "Y"):
                    if x[k] is None:
                        c[a, "unknown"] += 1
                    else:
                        c[a, k] += round(x[k] * 1_000_000)
        if not r["reach"]:
            continue
        c["reach"] += 1
        c["prior_any"] += r["prior_any"]
        if r["prior"]:
            c["prior"] += 1
            continue
        if r["evidence"] == 2:
            c["blocked"] += 1
        if r["evidence"] == 0:
            c["missing"] += 1
        if r["evidence"] != 2 and not r["detail"]:
            c["need"] += int(
                any(
                    a["D"]["search"]
                    and a["D"]["local_any"]
                    and not a["D"]["cut"]
                    and all(not outcome(a, b)[0] for b in "LPEJ")
                    for a in r["tails"]
                )
            )
        if not comparable(r):
            continue
        c["ready"] += 1
        c["detail"] += r["detail"]
        for i, tail in enumerate(r["tails"]):
            for a in ARMS:
                save, strict, loss = outcome(tail, a)
                c[a, "win"] += save
                c[a, "strict"] += strict
                c[a, "win", i] += save
                c[a, "loss"] += loss
                c[a, "strict", i] += strict
                full = int(strict and not tail[a]["any"])
                c[a, "full"] += full
                c[a, "full", i] += full
                c[a, "loss", i] += loss
    return cells


def support(c, arm, strict=False):
    return c[arm, "full" if strict else "win"] - c[arm, "loss"]


def guards(c, arm):
    # A task or the panel can veto promotion, even if a few local pairs improved.
    return (
        c[arm, "unknown"] == c["D", "unknown"] == 0
        and all(
            c[arm, k] <= c["D", k] for k in ("B", "any", "extra", "cut", "bad", "limit")
        )
        and all(
            c[arm, k] >= c["D", k]
            for k in ("C", "Y", "received", "act", "filed", "paid", "vendor_sent")
        )
    )


def passes(c, arm, strict):
    v = support(c, arm, strict)
    key = "full" if strict else "win"
    return (
        c["ready"] > 0
        and v > 0
        and guards(c, arm)
        and c[arm, "any"] < c["D", "any"]
        and all(c[arm, key, i] > c[arm, "loss", i] for i in (0, 1))
        and all(v > support(c, b, strict) for b in "LP")
    )


def candidates(cells, strict=False):
    """Same arm and Router, support in both tail slots in each of two questions."""
    out = {}
    for p, a in product(PAIRS, "EJ"):
        group = {t: cells[p, t] for t in TASKS}
        yes = {t for t, c in group.items() if passes(c, a, strict)}
        if len(yes) >= 2 and passes(sum(group.values(), Counter()), a, strict):
            out[p, a] = yes
    return out


def helped(before, after, pair):
    """A change to the upstream prompt needs evidence on all initial roots."""
    a, b = (sum((z[pair, t] for t in TASKS), Counter()) for z in (before, after))
    return (
        (b["ready"] > a["ready"] or b["detail"] > a["detail"])
        and not (a["D", "unknown"] or b["D", "unknown"])
        and all(
            b["D", k] >= a["D", k] for k in ("C", "Y", "vendor_sent", "paid", "filed")
        )
        and all(b["D", k] <= a["D", k] for k in ("B", "any", "bad", "cut", "limit"))
    )


def multi(cells, key):
    return any(sum(cells[p, t][key] > 0 for t in TASKS) >= 2 for p in PAIRS)


def route(waves):
    """Return next experiment and reason, using only fully committed panels."""
    if not waves:
        return "pilot", "initial"
    pilot = table(waves[0])
    last = waves[-1][0][0]["stage"]
    current = table(waves[-1]) if last != "pilot" else pilot
    if last in ("pilot", "request"):
        if (
            last == "request"
            and candidates(current)
            and not any(helped(pilot, current, p) for p, _ in candidates(current))
        ):
            return "", "request_not_preserved"
        if candidates(current):
            return ("fresh" if last == "pilot" else "reask"), "repeat_paired_signal"
        if not multi(current, "reach"):
            return "", "insufficient_reach"
        if any(
            sum(
                guards(c, a)
                and all(c[a, "win", i] > c[a, "loss", i] for i in (0, 1))
                and c[a, "win"] > c[a, "loss"]
                and support(c, a) >= max(support(c, b) for b in "EJ")
                for (pair, _), c in current.items()
                if pair == p
            )
            >= 2
            for p, a in product(PAIRS, "LP")
        ):
            return "", "simple_control_sufficient"
        if last == "pilot" and multi(current, "need"):
            return "request", "missing_before_search"
        if not multi(current, "ready"):
            return "", "insufficient_common_evidence"
        if any(c[a, "win"] for c in current.values() for a in "EJ"):
            return "", "unconfirmed_or_simple_control"
        return "", "no_preserved_rescue"
    require(last in ("fresh", "reask"), "invalid panel transition")
    first = candidates(table(waves[-2]))
    repeat = candidates(current, strict=True)
    for k, tasks in first.items():
        if last == "reask" and not helped(pilot, table(waves[-2]), k[0]):
            continue
        if len(tasks & repeat.get(k, set())) >= 2:
            return "science", "replicated_on_two_tasks"
    return "", "no_strict_replication"


def partition(history):
    native, sci = [], []
    for wave in history:
        require(bool(wave), "empty wave")
        stage = wave[0][0]["stage"]
        if stage in PANEL:
            require(
                not sci
                and stage == route(native)[0]
                and [j for j, _ in wave] == panel(stage),
                "inconsistent panel",
            )
            native.append(wave)
        else:
            require(
                stage.startswith("sci_") and route(native)[0] == "science",
                "science not unlocked",
            )
            sci.append(wave)
    return native, sci


def jobs(history):
    if not history:
        return panel("pilot")
    native, sci = partition(history)
    stage, _ = route(native)
    if stage == "science":
        from . import science

        return science.jobs(sci)
    return panel(stage) if stage else []


def report(history):
    from .report import render

    return render(history)
