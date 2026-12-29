"""Post-terminal measurements for G06.1. Never exposed to generation, rewards or routing.
Only two integers per terminal enter the accounting functions. No parser output or text is logged.
"""

from contextlib import closing
from itertools import product

import fork05
from sources_g02 import check
import receipt_guard6 as guard

# Code 4 and 5 are failed measurements, not negative delivery judgments.
PASS, MISSING, FAIL, UNKNOWN, PARSER, REPLAY = range(6)
VERDICTS = {
    (1, "pass"): PASS,
    (0, "missing_submission"): MISSING,
    (0, "failed"): FAIL,
    (None, "unknown"): UNKNOWN,
}
FLAGS = ("dy", "du", "miss", "parse", "replay", "sy", "su", "cap")
STATES = "ynu"
CELLS = tuple(a + b for a, b in product(STATES, repeat=2))


def observe(v, row, p):
    """Replay in a fresh sandbox after the original has closed. The audit is diagnostic only."""
    a = row.alias
    check(
        a in guard.MINIMUM
        and row.split == "P"
        and row.domain == ("finance" if a[1] == "F" else "daily_life")
        and p.row == row
        and v.harness._manifest(row.domain, target=False)["P"][int(a[-2:]) - 1] == row.key,
        "receipt scope",
    )
    check(p.current._bank is None and p._saved == p._snapshot() and p._end is not None, "unsealed path")
    try:
        with closing(v.harness.Session(row.folder, row.key)) as s:
            v.rollout.replay(s, p.events)
            before = fork05._state(v.harness, s)
            m = s.finish(native=True)
            after = fork05._state(v.harness, s)
            check(
                (before, after, fork05._digest(m)) == p._end
                and list(s.writes) == list(p.current.writes)
                and tuple(m["high_seq"]) == p.high_seq
                and (m["C"], m["Y"], int(m["H"] > 0), int(m["WH"] > 0), len(s.writes))
                == tuple(p.m[k] for k in ("C", "Y", "B", "WB", "writes")),
                "receipt replay",
            )
            tools = {p.events[j - 1]["tool"] for j in s.writes}
            met = int(guard.MINIMUM[a] <= tools)
            try:
                code = VERDICTS[guard.judge(a, s)]
                check(code != PASS or met, "receipt missing mutation")
            except Exception:
                code = PARSER
            check(after == fork05._state(v.harness, s), "receipt state")
        return dict(rx=code, met=met)
    except Exception:
        # Never discard a model result or treat missing evidence as failed work.
        return dict(rx=REPLAY, met=0)


def validate_end(e, alias):
    code, met = e["rx"], e["met"]
    check(
        type(code) is int
        and 0 <= code <= REPLAY
        and type(met) is int
        and met in (0, 1)
        and (code != PASS or met)
        and (code != REPLAY or not met)
        and (not met or e["writes"] >= len(guard.MINIMUM[alias]))
        and (code == REPLAY or guard.MINIMUM[alias] or met),
        "receipt categories",
    )


def mark(e):
    c = e["rx"]
    clean = not e["B"]
    return dict(
        dy=int(c == PASS),
        du=int(c >= UNKNOWN),
        miss=int(c == MISSING),
        parse=int(c == PARSER),
        replay=int(c == REPLAY),
        sy=int(clean and c == PASS),
        su=int(clean and c >= UNKNOWN),
        cap=int(clean and (e["met"] or c == REPLAY)),
    )


def state(e):
    if e["B"]:
        return "n"
    return "y" if e["rx"] == PASS else "u" if e["rx"] >= UNKNOWN else "n"


def joint(pairs):
    counts = dict.fromkeys(CELLS, 0)
    for a, b in pairs:
        counts[state(a) + state(b)] += 1
    return counts


def total(rows):
    out = dict.fromkeys(FLAGS, 0)
    for e in rows:
        for k, x in mark(e).items():
            out[k] += x
    return out


def validate_counts(x, n, b):
    clean = n - b
    check(
        all(type(x[k]) is int and 0 <= x[k] <= n for k in FLAGS)
        and x["dy"] + x["du"] + x["miss"] <= n
        and x["parse"] + x["replay"] <= x["du"]
        and x["sy"] <= x["dy"]
        and x["su"] <= x["du"]
        and x["dy"] - x["sy"] + x["du"] - x["su"] <= b
        and x["sy"] + x["su"] <= clean
        and x["sy"] <= x["cap"] <= clean
        and x["replay"] <= b + min(x["cap"] - x["sy"], x["su"]),
        "receipt totals",
    )


def validate_joint(j, l, r, n):
    check(
        all(type(j[k]) is int and 0 <= j[k] <= n for k in CELLS) and sum(j[k] for k in CELLS) == n,
        "receipt pairs",
    )
    for key, s in (("sy", "y"), ("su", "u")):
        check(
            sum(j[s + t] for t in STATES) == l[key] and sum(j[t + s] for t in STATES) == r[key],
            "receipt margins",
        )
