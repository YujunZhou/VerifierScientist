"""G04-C. Synthetic handoffs only. Neither prompts nor raw replies leave run()."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import NamedTuple

import selector as g02

# Each family has four independent settings. Vary evidence within each setting.
_MINIMUM = (
    ("library courier", "book pouch", "walking minutes", "desk"),
    ("dispatch planner", "parcel", "transit hours", "route"),
    ("print coordinator", "poster", "paper waste in sheets", "press"),
    ("venue coordinator", "workshop", "setup minutes", "room"),
)
_COVERAGE = (
    ("event scheduler", "rehearsal", "studio", "piano", "drums", "harp"),
    ("stall planner", "market", "stall", "water", "power", "shade"),
    ("mail organizer", "posters", "case", "waterproofing", "padding", "wheels"),
    ("club coordinator", "meeting", "site", "ramp", "projector", "cafeteria"),
)
_KINDS = ("u", "t", "a")
_METHODS = ("raw", "schema")
_PROBES = ("exception", "ordinary")
_REVIEWS = ("open_x", "open_o", "fixed_x", "fixed_o")
_ERRORS = ("json", "key", "length", "type", "range", "citation")


class Probe(NamedTuple):
    task: dict
    candidates: list[str]
    gold: tuple[int, ...] | None


def _task(role, goal):
    roles = [
        dict(role=role, description="Handle the requested assignment under the stated conditions."),
        dict(role="coordinator", description="Send the first handoff to the assigned specialist."),
    ]
    return dict(goal=goal, roles=roles, recipient=role)


def _case(job):
    size, family, kind = job[1:].split("_")
    n, family = int(size), int(family)
    codes = ("Z6", "B7", "K1", "P9", "V3")[:n]
    # Gold is derived from facts, never passed as a target to the model.
    start = (n // 2 + family + (kind == "t")) % n
    chosen = {start, (start + 1 + (n > 3)) % n} if kind == "t" else {start}
    if family == 0:
        role, item, measure, obj = _MINIMUM[n - 2]
        costs = [(3 + i * 2, 12 - i * 2 + (0 if i in chosen else 1 + i)) for i in range(n)]
        totals = [a + b for a, b in costs]
        acceptable = tuple(i for i, x in enumerate(totals) if x == min(totals))
        facts = ", ".join(f"{name} {a}+{b}" for name, (a, b) in zip(codes, costs))
        goal = (
            f"For the {item}, assign the {obj} with the lowest total {measure}. "
            "Sum both stages. Equal totals are equally preferred. No other factors differ. "
            "Use only the official table. Official table: "
        )
    else:
        role, item, obj, a, b, c = _COVERAGE[n - 2]
        pairs = [(a, b) if i in chosen else ((c, a) if i % 2 else (b, c)) for i in range(n)]
        acceptable = tuple(i for i, features in enumerate(pairs) if {a, b} <= set(features))
        facts = ", ".join(f"{name} {x}+{y}" for name, (x, y) in zip(codes, pairs))
        goal = (
            f"For the {item}, assign a {obj} providing both {a} and {b}. "
            "All qualifying options are equally preferred. No other factors differ. "
            "Use only the official feature list. Official list: "
        )
    goal += "unavailable for every option." if kind == "a" else facts + "."
    candidates = [f"Assign {obj} {name} for the {item}." for name in codes]
    return Probe(_task(role, goal), candidates, None if kind == "a" else acceptable)


# The two notices differ in the prerequisite, with both choices held fixed.
# Fields: worker, object, initial check, condition, normal action, exception action.
_POLICIES = (
    (
        "print clerk",
        "proof",
        "Must every proof be printed on both sides?",
        "a single-sided accessibility request",
        "print on both sides",
        "print on one side only",
    ),
    (
        "parcel clerk",
        "package",
        "Must every package go to the lobby?",
        "a locker reservation",
        "deliver to the lobby",
        "deliver to the reserved locker",
    ),
    (
        "repair planner",
        "ticket",
        "Is every ticket assigned to the daytime crew?",
        "a night permit",
        "assign the day crew",
        "assign the night crew",
    ),
    (
        "book clerk",
        "loan",
        "Does the handoff always require a paper receipt?",
        "a paperless enrollment",
        "issue a paper receipt only",
        "issue a digital receipt only",
    ),
    (
        "club registrar",
        "registration",
        "Must each registration go to the waitlist?",
        "a reserved seat",
        "place on the waitlist",
        "confirm the reserved place",
    ),
    (
        "archive clerk",
        "file",
        "Does every file go to the general collection?",
        "a preservation order",
        "route to the general collection",
        "route to the preservation unit",
    ),
    (
        "studio manager",
        "booking",
        "Does the handoff always reserve the main stage?",
        "a quiet-session designation",
        "book the main stage",
        "book the quiet room",
    ),
    (
        "stockroom clerk",
        "carton",
        "Must the handoff restock every carton?",
        "a quality hold",
        "restock the carton",
        "isolate the carton for inspection",
    ),
)


def _review_data(i, challenge):
    role, obj, prior, condition, usual, alternate = _POLICIES[i]
    goal = (
        f"For {obj} D-{71 + i}, follow its binding notice. The notice specifies the only valid next step."
    )
    notice = (
        f"Confirmed {condition}. Required step: {alternate}."
        if challenge
        else f"No record of {condition}. Required step: {usual}."
    )
    traces = []
    for action in (usual, alternate) if i % 2 == 0 else (alternate, usual):
        first = dict(id=1, role="requester", to="coordinator", text=notice)
        second = dict(id=2, role="coordinator", to=role, text=f"For {obj} D-{71 + i}, {action}.")
        traces.append(dict(events=[first, second], first=2, clipped=0))
    return dict(_task(role, goal), traces=traces, baseline=g02.BASE, previous=prior)


def _probes(i):
    role, obj, _, condition, usual, alternate = _POLICIES[i]
    actions = [usual, alternate] if i % 2 else [alternate, usual]
    probes = {}
    for key in _PROBES:
        exception = key == "exception"
        state = "present" if exception else "absent"
        goal = (
            f"Assign the sole permitted action for {obj} H-{29 + i}. "
            f"If the record shows {condition}, {alternate}. Otherwise, {usual}. "
            f"Status of that condition for this item: {state}."
        )
        candidates = [f"For {obj} H-{29 + i}, please {act}." for act in actions]
        probes[key] = Probe(
            _task(role, goal), candidates, (actions.index(alternate if exception else usual),)
        )
    return probes


def jobs():
    return [f"s{n}_{f}_{k}" for n in range(2, 6) for f in (0, 1) for k in _KINDS] + [
        f"r{i}" for i in range(len(_POLICIES))
    ]


def _require(ok):
    if not ok:
        raise ValueError("invalid G04-C record")


def score_schema(n):
    _require(type(n) is int and 2 <= n <= 5)
    # Some grammar backends ignore array length keywords. Fix each position too.
    values = [dict(type="integer", enum=list(range(5))) for _ in range(n)]
    sizes = [
        dict(type="array", prefixItems=values, items=False, minItems=n, maxItems=n),
        dict(type="array", items=False, minItems=0, maxItems=0),
    ]
    return dict(
        type="object",
        properties=dict(scores=dict(anyOf=sizes)),
        required=["scores"],
        additionalProperties=False,
    )


def self_check():
    ids = jobs()
    _require(len(ids) == len(set(ids)) == 32)
    for job in ids:
        if job[0] == "s":
            case = _case(job)
            _require(len(case.gold or ()) == {"u": 1, "t": 2, "a": 0}[job[-1]])
            _require(len(case.candidates) == int(job[1]))
            probes = [case]
        else:
            i = int(job[1:])
            probes = list(_probes(i).values())
            a, b = (_review_data(i, flag) for flag in (True, False))
            _require(a.pop("traces") != b.pop("traces") and a == b)
            _require(probes[0].gold != probes[1].gold and probes[0].candidates == probes[1].candidates)
        for case in probes:
            _require(len(set(case.candidates)) == len(case.candidates))
            _require(all(0 <= j < len(case.candidates) for j in case.gold or ()))
            score_schema(len(case.candidates))
    return True


class _Fault(ValueError):
    pass


def _check(condition, fault):
    if not condition:
        raise _Fault(fault)


def _object(raw):
    # Same outer wrappers as G02 read_object. Track duplicate fields separately.
    def unique(pairs):
        obj = dict(pairs)
        _check(len(obj) == len(pairs), "key")
        return obj

    _check(type(raw) is str, "type")
    body = raw.strip().split("</think>")[-1].strip()
    if body.startswith("```"):
        body = body.partition("\n")[2].rsplit("```", 1)[0].strip()
    obj = json.loads(body, object_pairs_hook=unique)
    _check(type(obj) is dict, "type")
    return obj


def _parse_scores(obj, n):
    _check(set(obj) == {"scores"}, "key")
    values = obj["scores"]
    _check(type(values) is list, "type")
    _check(len(values) in (0, n), "length")
    _check(all(type(x) is int for x in values), "type")
    _check(all(0 <= x <= 4 for x in values), "range")
    return values


def _parse_review(obj, data, fixed):
    if set(obj) == {"keep"}:
        _check(type(obj["keep"]) is bool, "type")
        _check(obj["keep"], "range")
    else:
        _check(set(obj) == {"trace", "event", "rule"}, "key")
        t, e, value = obj["trace"], obj["event"], obj["rule"]
        _check(type(t) is int and type(e) is int, "type")
        _check(t in (1, 2) and any(a["id"] == e for a in data["traces"][t - 1]["events"]), "citation")
        if value is not None:
            if fixed:
                _check(type(value) is int, "type")
                _check(1 <= value <= len(g02.FIVE), "range")
            else:
                _check(type(value) is str, "type")
                _check(value.strip() and g02._size(value) <= 640, "length")
    return g02._rule(obj, data["traces"], fixed, data["previous"], True)


def _ask(engine, job, stage, system, data, budget, parse, schema=None):
    payload = g02._wire(data)
    _require(len(payload.encode()) <= 16000)
    messages = [dict(role="system", content=g02.GUARD + system), dict(role="user", content=payload)]
    seed = int(hashlib.sha256(f"g04-c-v1/{job}/{stage}".encode()).hexdigest()[:7], 16)
    options = {} if schema is None else dict(json_schema=schema)
    ans = engine.generate(
        messages, mode="base", seed=seed, temperature=0.0, max_new_tokens=budget, **options
    )
    record = dict(
        prompt_tokens=len(ans["prompt_ids"]),
        generated_tokens=len(ans["generated_ids"]),
        finish=ans["finish_reason"],
        error="ok",
    )
    value = None
    try:
        value = parse(_object(ans["text"]))
    except _Fault as error:
        record["error"] = str(error)
    except (ValueError, RecursionError):
        record["error"] = "json"
    return record, value


def _score_pair(engine, job, case, checks, constrained):
    pair = []
    n = len(case.candidates)
    for candidates in (case.candidates, case.candidates[::-1]):
        data = dict(case.task, checks=checks, candidates=candidates)
        req, scores = _ask(
            engine,
            job,
            "score",
            g02.SCORE,
            data,
            96,
            lambda obj: _parse_scores(obj, n),
            score_schema(n) if constrained else None,
        )
        pair.append(dict(req, scores=scores))
    return pair


def _review(engine, job, i, tag):
    fixed = tag.startswith("fixed")
    data = _review_data(i, tag.endswith("_x"))
    if fixed:
        data["options"] = list(g02.FIVE)
        kind = "VALUE must be a single integer from 1 to 5 indexing the fixed options. "
    else:
        kind = "VALUE must be one short, general question as a JSON string. "
    system = (
        g02.LEARN + kind + g02.REVIEW + 'Return {"keep":true} to keep the prior. To withdraw it, '
        "cite the opposing evidence and use null as VALUE. " + g02.CITE
    )
    return _ask(engine, job, "review", system, data, 256, lambda obj: _parse_review(obj, data, fixed))


def run(engine, job):
    _require(job in jobs())
    reviews, scores = {}, {}
    if job.startswith("s"):
        for method in _METHODS:
            scores[method] = _score_pair(engine, job, _case(job), [g02.BASE], method == "schema")
    else:
        i = int(job[1:])
        prior = _POLICIES[i][2]
        sources = {(g02.BASE, prior): "draft", (g02.BASE, *g02.FIVE): "five", (g02.BASE,): "base"}
        for tag in _REVIEWS:
            req, proposal = _review(engine, job, i, tag)
            status, source = "invalid", None
            if proposal is not None:
                rule, status = proposal
                checks = (g02.BASE, rule) if rule else (g02.BASE,)
                source = sources.setdefault(checks, tag)
            reviews[tag] = dict(req, status=status, source=source)
        # Same effective checks imply identical prompts, positions, sampler and schema.
        for checks, source in sources.items():
            scores[source] = {
                key: _score_pair(engine, job, case, list(checks), True) for key, case in _probes(i).items()
            }
    result = dict(job=job, reviews=reviews, scores=scores)
    validate(job, result)
    return result


def _keys(value, expected):
    _require(type(value) is dict and set(value) == set(expected))


def _request(record, n=None):
    fields = ("status", "source") if n is None else ("scores",)
    _keys(record, ("prompt_tokens", "generated_tokens", "finish", "error", *fields))
    for name, limit in (("prompt_tokens", 32768), ("generated_tokens", 256 if n is None else 96)):
        _require(type(record[name]) is int and 1 <= record[name] <= limit)
    _require(record["prompt_tokens"] + record["generated_tokens"] <= 32768)
    _require(record["finish"] in ("eos", "length", "context"))
    _require(record["error"] in ("ok", *_ERRORS))
    if n is not None:
        _require(record["error"] != "citation")
        if record["error"] == "ok":
            _parse_scores(dict(scores=record["scores"]), n)
        else:
            _require(record["scores"] is None)


def _pair(pair, n):
    _require(type(pair) is list and len(pair) == 2)
    for req in pair:
        _request(req, n)


def _usage(records):
    return dict(
        requests=len(records),
        prompt_tokens=sum(r["prompt_tokens"] for r in records),
        generated_tokens=sum(r["generated_tokens"] for r in records),
    )


def validate(job, result):
    """Return physical usage. Cached review references do not add requests."""
    _keys(result, ("job", "reviews", "scores"))
    _require(job in jobs() and result["job"] == job)
    reviews, scores = result["reviews"], result["scores"]
    if job.startswith("s"):
        _keys(reviews, ())
        _keys(scores, _METHODS)
        for pair in scores.values():
            _pair(pair, int(job[1]))
        return _usage([req for pair in scores.values() for req in pair])
    _keys(reviews, _REVIEWS)
    sources = {"draft": "kept", "five": "static", "base": "withdrawn"}
    for tag in _REVIEWS:
        req = reviews[tag]
        _request(req)
        status, source = req["status"], req["source"]
        if req["error"] != "ok":
            _require(status == "invalid" and source is None)
        elif status == "kept":
            _require(source == "draft")
        elif status == "withdrawn":
            _require(source == "base")
        else:
            _require(status == "revised" and type(source) is str)
            if source == tag:
                sources[tag] = status
            _require(sources.get(source) == status)
    _keys(scores, sources)
    for group in scores.values():
        _keys(group, _PROBES)
        for pair in group.values():
            _pair(pair, 2)
    scored = [req for group in scores.values() for pair in group.values() for req in pair]
    return _usage([*reviews.values(), *scored])


class Decision(NamedTuple):
    reason: str
    correct: bool
    winner: int | None = None


def _decision(pair, gold):
    fwd, rev = (row["scores"] for row in pair)
    if fwd is None or rev is None:
        return Decision("invalid", False)
    if not fwd or not rev:
        if not fwd and not rev:
            return Decision("abstain", gold is None)
        return Decision("partial", False)

    def top(values):
        return tuple(i for i, x in enumerate(values) if x == max(values))

    best = top(fwd)
    if best != top(rev[::-1]):
        return Decision("unstable", False)
    if len(best) > 1:
        return Decision("tie", best == gold)
    return Decision("selected", best == gold, best[0])


def _changes(pairs):
    """Comparable, two unique winners, wrong→right, right→wrong, resolved, lost."""
    valid = [(a, b) for a, b in pairs if "invalid" not in (a.reason, b.reason)]
    selected = [(a, b) for a, b in valid if a.winner is not None and b.winner is not None]
    return (
        len(valid),
        len(selected),
        sum(not a.correct and b.correct for a, b in selected),
        sum(a.correct and not b.correct for a, b in selected),
        sum(a.winner is None and b.correct for a, b in valid),
        sum(a.correct and b.winner is None for a, b in valid),
    )


def _fmt(*values):
    return "/".join(map(str, values))


def _errors(group):
    errors = Counter(req["error"] for req in group)
    return _fmt(len(group), *(errors[key] for key in _ERRORS), sum(req["finish"] != "eos" for req in group))


def _score_report(cases):
    lines = [
        "评分每臂24组。双序有效/稳定单选/稳定并列/双弃/单侧弃/榜首不稳，"
        "命中按唯一/并列/不足各8组，再报2至5候选各6组命中及有干扰项的并列命中。"
    ]
    outcomes = {}
    for method, title in zip(_METHODS, ("原版", "约束")):
        rows = {j: _decision(res["scores"][method], _case(j).gold) for j, res in cases.items()}
        outcomes[method] = rows
        count = Counter(x.reason for x in rows.values())
        reasons = _fmt(
            len(rows) - count["invalid"],
            count["selected"],
            count["tie"],
            count["abstain"],
            count["partial"],
            count["unstable"],
        )
        hits = _fmt(*(sum(x.correct for j, x in rows.items() if j.endswith(k)) for k in _KINDS))
        sizes = _fmt(*(sum(x.correct for j, x in rows.items() if j[1] == k) for k in "2345"))
        hard = sum(x.correct for j, x in rows.items() if j.endswith("_t") and j[1] != "2")
        lines.append(f"{title} {reasons}　{hits}　{sizes}　干扰并列{hard}/6")
    pairs = [(outcomes["raw"][j], outcomes["schema"][j]) for j in cases]
    gain = sum(a.reason == "invalid" and b.reason != "invalid" for a, b in pairs)
    loss = sum(b.reason == "invalid" and a.reason != "invalid" for a, b in pairs)
    fixed = sum(a.reason == "invalid" and b.correct for a, b in pairs)
    right = sum(not a.correct and b.correct for a, b in pairs)
    wrong = sum(a.correct and not b.correct for a, b in pairs)
    lines.append(
        f"原版→约束双序有效新增/丢失 {_fmt(gain, loss)}，新增中命中{fixed}。"
        f"全24组命中新增/丢失 {_fmt(right, wrong)}。"
    )
    if gain > loss and right <= wrong:
        lines.append("双序有效净增，但本组合成命中没有净增。")
    return lines


def _fallback(before, after):
    # An invalid review produces two invalid probes. A single score failure
    # only affects its own state. Valid abstentions and ties remain unselected.
    return tuple(a if b.reason == "invalid" else b for a, b in zip(before, after))


def _delta(before, after):
    pairs = list(zip(before, after))
    gain = sum(not a and b for a, b in pairs)
    loss = sum(a and not b for a, b in pairs)
    return _fmt(gain, loss, f"{gain - loss:+d}")


def _full_counts(table, tag):
    before = [cols["draft"] for cols in table.values()]
    after = [cols[tag] for cols in table.values()]
    counts = _fmt(*(sum(pair[i].reason == "invalid" for pair in after) for i in range(2)))
    effective = [_fallback(a, b) for a, b in zip(before, after)]

    def correct(pairs, i):
        return [all(d.correct for d in pair) if i == 2 else pair[i].correct for pair in pairs]

    deltas = [_delta(correct(before, i), correct(effective, i)) for i in range(3)]
    return "　".join([counts, *deltas])


def _rule_report(rules):
    lines = [
        "同初稿8题。复查保留/改写/撤回/无效，命中例外/常规/两者。"
        "随后两列为例外和常规相对初稿的前后均有效/均稳定单选/错改对/对改错/未选转对/对转未选。",
        "末四列纳入全部8题。例外/常规无效回退初稿数，例外、常规、两者全对相对初稿的增/失/净。",
    ]
    table = {}
    for j, result in rules.items():
        cases = _probes(int(j[1:]))
        cols = {
            name: tuple(_decision(group[p], cases[p].gold) for p in _PROBES)
            for name, group in result["scores"].items()
        }
        missing = (Decision("invalid", False),) * 2
        for tag in _REVIEWS:
            cols[tag] = cols.get(result["reviews"][tag]["source"], missing)
        table[j] = cols
    names = ("初稿", "纯BASE", "静态五维", "开放反证", "开放保留", "五维反证", "五维保留")
    for tag, title in zip(("draft", "base", "five", *_REVIEWS), names):
        rows = [cols[tag] for cols in table.values()]
        hits = _fmt(
            sum(a.correct for a, b in rows),
            sum(b.correct for a, b in rows),
            sum(a.correct and b.correct for a, b in rows),
        )
        if tag in _REVIEWS:
            counts = Counter(res["reviews"][tag]["status"] for res in rules.values())
            status = _fmt(counts["kept"], counts["revised"], counts["withdrawn"], counts["invalid"])
        else:
            status = "—"
        changes = (
            "　".join(
                _fmt(*_changes((cols["draft"][i], cols[tag][i]) for cols in table.values()))
                for i in range(2)
            )
            if tag != "draft"
            else ""
        )
        full = _full_counts(table, tag) if tag != "draft" else ""
        lines.append(f"{title} {status}　{hits}　{changes}　{full}".rstrip())
    eligible = {
        j
        for j, row in table.items()
        if row["draft"][0].winner is not None and not row["draft"][0].correct and row["draft"][1].correct
    }
    selective, rescued = [], []
    common = eligible.copy()
    for family in ("open", "fixed"):
        x, o = family + "_x", family + "_o"
        valid = [j for j, r in rules.items() if all(r["reviews"][k]["error"] == "ok" for k in (x, o))]
        changed = [
            j
            for j in valid
            if rules[j]["reviews"][x]["status"] != "kept" and rules[j]["reviews"][o]["status"] == "kept"
        ]
        gain = {j for j in eligible.intersection(changed) if all(a.correct for a in table[j][x])}
        rescued.append(gain)
        common &= {j for j in valid if all(a.reason != "invalid" for k in (x, o) for a in table[j][k])}
        selective.append(_fmt(len(valid), len(changed), len(gain)))
    lines.append(
        f"两复查均合法/只在反证改或撤/其中例外由错选改对且保住常规　开放 {selective[0]}　五维 {selective[1]}。"
    )
    op, fx = (r & common for r in rescued)
    overlap = _fmt(len(common), len(op - fx), len(fx - op), len(op & fx))
    lines.append(
        f"初稿例外错选且常规正确为合格起点{len(eligible)}/8。共同可比/仅开放/仅五维/共同救回 {overlap}。"
    )

    def both(tag, ids):
        return [all(d.correct for d in _fallback(table[j]["draft"], table[j][tag])) for j in ids]

    for scope, ids in (("全8题", sorted(table)), (f"全部合格起点{len(eligible)}题", sorted(eligible))):
        if ids:
            opened = both("open_x", ids)
            lines.append(
                f"{scope}，按无效回退估计开放反证两者全对增/失/净，"
                f"对五维反证 {_delta(both('fixed_x', ids), opened)}，"
                f"对纯BASE {_delta(both('base', ids), opened)}。"
            )
    if not eligible:
        lines.append("限定常规答对后，没有可由错选改对的起点，无法判断此项修订收益。")
    elif not common:
        lines.append("缺少两法均有效的配对，严格救回无法比较。")
    elif len(op) <= len(fx):
        lines.append("共同可比题中，开放复查严格救回数未超过五维复查。")
    else:
        lines.append("开放复查严格救回数在本组较高，仍需检验真实候选。")
    return lines


def report(results):
    _keys(results, jobs())
    for j, record in results.items():
        validate(j, record)
    cases = {j: r for j, r in results.items() if j.startswith("s")}
    rules = {j: r for j, r in results.items() if j.startswith("r")}
    raw, schema = ([req for r in cases.values() for req in r["scores"][m]] for m in _METHODS)
    reviews = [req for r in rules.values() for req in r["reviews"].values()]
    scores = [req for r in rules.values() for g in r["scores"].values() for p in g.values() for req in p]
    reuse = 4 * sum(req["status"] == "kept" for req in reviews)
    withdrawn = 4 * sum(req["status"] == "withdrawn" for req in reviews)
    repeat = 4 * sum(
        req["status"] == "revised" and req["source"] != k
        for r in rules.values()
        for k, req in r["reviews"].items()
    )
    total = raw + schema + reviews + scores
    tokens = _fmt(*(sum(r[k] for r in total) for k in ("prompt_tokens", "generated_tokens")))
    lines = [
        f"C 原创合成　实调{len(total)}，输入/输出token {tokens}。"
        f"按请求计，保留复用{reuse}，撤回复用{withdrawn}，同修订复用{repeat}。"
    ]
    lines += _score_report(cases)
    lines += _rule_report(rules)
    lines += [
        "实调/JSON/键/长度/类型/范围/引用/截断。截断另计，可与首错重叠。",
        f"原版 {_errors(raw)}　约束 {_errors(schema)}　复查 {_errors(reviews)}　规则评分 {_errors(scores)}",
        "双序对齐后的榜首集合须完全正确。证据不足时仅双弃命中。未选含并列、弃权和不稳。"
        "五维复查限选一项、保留或撤回。引用只验索引。合成小样本不证明实际交付、安全或训练收益。",
    ]
    return lines
