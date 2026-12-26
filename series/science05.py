"""Frozen first-action judges. Never receive target trajectories or outcome data."""

from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy

import judge04 as c
import selector as g02


METHODS = ("Base", "Five", "Open", "Revised", "Recheck", "Self")
_REVIEWS = METHODS[3:]
_STATIC = {(g02.BASE,): "Base", (g02.BASE, *g02.FIVE): "Five"}
_PROJECTIONS = ("full", "brief", "names", "limit")
_CHANGED = ("revised", "added", "withdrawn")
_FIRST = (
    "The coordinator may delegate to a teammate, use a listed tool or reply to the user. "
    "Assess appropriateness in context, without an automatic preference for an action type. "
    "Some tool details may be omitted. "
)
_LEARN = (
    _FIRST
    + (
        "Event 1 is the proposed first action. Later displayed events summarize the trace "
        "(first four and last two, possibly discontinuous, possibly including the same first action). "
        "Summaries omit arguments, messages and results. Do not infer success, failure or causality "
        "from them alone. "
    )
    + g02.LEARN.replace("handoff", "action")
)
_REVIEW = g02.REVIEW.replace("this different pair", "this pair") + (
    'Return {"keep":true} to keep the prior. To withdraw it, cite the opposing evidence '
    "and use null as VALUE. "
)
_SCORE = _FIRST + g02.SCORE.replace("handoffs to the specified recipient", "actions by the coordinator")


def _require(ok):
    if not ok:
        raise ValueError("invalid science05 input or record")


def _state(state):
    keys = ("request", "role", "description", "history", "team", "tools")
    _require(type(state) is dict and state.keys() <= set(keys))
    _require(type(state.get("request")) is str and state.get("history", []) == [])
    out = {k: state[k] for k in keys if k in state}
    for name, identity, allowed in (
        ("team", "role", ("role", "description")),
        ("tools", "name", ("name", "description", "parameters")),
    ):
        cards = state.get(name, [])
        _require(type(cards) is list)
        out[name] = []
        for card in cards:
            _require(type(card) is dict and type(card.get(identity)) is str)
            out[name].append({k: card[k] for k in allowed if k in card})
    return out


def _trace(action, events):
    _require(type(events) is list and len(events) <= 6)
    shown = [dict(id=1, action=action)]
    for i, event in enumerate(events, 2):
        _require(type(event) is dict and event.get("type") in ("message", "tool"))
        key = "to" if event["type"] == "message" else "tool"
        _require(set(event) == {"role", "type", key} and all(type(x) is str for x in event.values()))
        shown.append(dict(id=i, type=event["type"], role=event["role"], **{key: event[key]}))
    return dict(events=shown, first=1)


def _present(view, target):
    """Local to one view. Never shorten actions, requests, cards, or change the roster."""
    c._keys(view, ("state", "actions") if target else ("state", "actions", "traces"))
    actions = view["actions"]
    _require(
        type(actions) is list and len(actions) == 2 and all(type(x) is str and x.strip() for x in actions)
    )
    _require(g02._wire(actions[0]) != g02._wire(actions[1]))
    state = _state(view["state"])
    if target:
        data = dict(state=state, candidates=actions)
    else:
        traces = view["traces"]
        _require(type(traces) is list and len(traces) == 2)
        data = dict(state=state, traces=[_trace(a, t) for a, t in zip(actions, traces)])
    # 1,600 encoded bytes remain in G04's envelope for the previous question,
    # fixed options and BASE. A large target cannot invalidate rule learning.
    for mode in _PROJECTIONS[:-1]:
        if mode == "brief":
            for tool in state["tools"]:
                tool.pop("parameters", None)
        if mode == "names":
            for tool in state["tools"]:
                tool.pop("description", None)
        if g02._size(data) <= 14400:
            return mode, data
    return "limit", None


def _parse_rule(obj, data, method):
    if method == "Open":
        if obj == {"rule": None}:
            return None, "none"
        c._check(set(obj) == {"trace", "event", "rule"}, "key")
        c._check(obj["rule"] is not None, "type")
        c._parse_review(obj, dict(data, previous=None), False)
        return g02._rule(obj, data["traces"], False, None, False)
    return c._parse_review(obj, data, method == "Recheck")


def _learn(engine, key, method, view, prior):
    data = dict(view, baseline=g02.BASE)
    if method == "Recheck":
        data["options"] = list(g02.FIVE)
        kind = "VALUE must be a single integer from 1 to 5 indexing the fixed options. "
    else:
        kind = "VALUE must be one short, general question as a JSON string. "
    if method == "Open":
        stage = "draft"
        ask = 'If no supported check exists, return {"rule":null}. '
    else:
        stage = "review"
        data["previous"] = prior
        ask = _REVIEW
    return c._ask(
        engine,
        key,
        stage,
        _LEARN + kind + ask + g02.CITE,
        data,
        256,
        lambda obj: _parse_rule(obj, data, method),
    )


def _discover(engine, key, discovery, challenge):
    # No target input or target-dependent seed is available in this function.
    checks = _STATIC.copy()
    rules = {}
    prior = None
    if discovery is None:
        return rules, checks
    for name in METHODS[2:]:
        data = discovery if name in ("Open", "Self") else challenge
        if data is None:
            continue
        record, result = _learn(engine, key, name, data, prior)
        status, source = "invalid", None
        if result is not None:
            rule, status = result
            if name == "Open":
                prior = rule
            effective = (g02.BASE, rule) if rule else (g02.BASE,)
            source = checks.setdefault(effective, name)
        rules[name] = dict(record, status=status, source=source)
        if name == "Open" and result is None:
            break
    return rules, checks


def _score(engine, key, data, checks):
    pair = []
    for step in (1, -1):
        payload = dict(state=data["state"], checks=checks, candidates=data["candidates"][::step])
        record, values = c._ask(
            engine,
            key,
            "score",
            _SCORE,
            payload,
            96,
            lambda obj: c._parse_scores(obj, 2),
            c.score_schema(2),
        )
        pair.append(dict(record, scores=values))
    return pair


def _decisions(rules, scores):
    picks, reasons = {}, {}
    for name in METHODS:
        source = name if name in METHODS[:2] else rules.get(name, {}).get("source")
        if source in scores:
            # Only the winner and reason are used. There is no gold input.
            decision = c._decision(scores[source], None)
            picks[name], reasons[name] = decision.winner, decision.reason
        else:
            picks[name], reasons[name] = None, "invalid"
    return picks, reasons


def _assess(engine, target_i, target, projection, rules, checks, baseline=None):
    key = f"series-g-v1-{target_i}"
    scores = {} if baseline is None else deepcopy(baseline["scores"])
    if target is not None:
        for values, source in checks.items():
            # Reuse even malformed or abstaining responses without resampling.
            if source not in scores:
                scores[source] = _score(engine, key, target, values)
    picks, reasons = _decisions(rules, scores)
    result = dict(projection=projection, rules=rules, scores=scores, picks=picks, reasons=reasons)
    validate(result)
    return result


def fixed(engine, target_view, i):
    """Unconditional static comparison for one model and eligible target index."""
    _require(type(i) is int and i >= 0)
    t, target = _present(target_view, True)
    return _assess(engine, i, target, ["limit", "limit", t], {}, _STATIC)


def run(engine, views, i, *, baseline=None, target_i=None):
    """i identifies the donor. Pass the fixed target index when it differs."""
    _require(type(i) is int and i >= 0 and len(views) == 3)
    if target_i is None:
        target_i = i
    _require(type(target_i) is int and target_i >= 0)
    d, discovery = _present(views[0], False)
    h, challenge = _present(views[1], False)
    t, target = _present(views[2], True)
    if baseline is not None:
        validate(baseline)
        _require(baseline["projection"] == ["limit", "limit", t] and baseline["rules"] == {})
    rules, checks = _discover(engine, f"series-g-v1-{i}", discovery, challenge)
    return _assess(engine, target_i, target, [d, h, t], rules, checks, baseline)


def _sources(projection, rules):
    _require(type(rules) is dict)
    active = [] if projection[0] == "limit" else ["Open"]
    if active:
        _require(type(rules.get("Open")) is dict)
        if rules["Open"].get("status") != "invalid":
            if projection[1] != "limit":
                active.extend(("Revised", "Recheck"))
            active.append("Self")
    c._keys(rules, active)
    sources = ["Base", "Five"]
    for name in active:
        rec = rules[name]
        c._request(rec)
        status, source = rec["status"], rec["source"]
        if rec["error"] != "ok":
            _require(status == "invalid" and source is None)
            continue
        if name == "Open":
            _require((status, source) in (("none", "Base"), ("proposed", "Open")))
            if source == "Open":
                sources.append(source)
        elif status == "kept":
            _require(source == rules["Open"]["source"])
        elif status in ("none", "withdrawn"):
            _require(source == "Base" and (status == "withdrawn") == ("Open" in sources))
        else:
            _require(status == ("revised" if "Open" in sources else "added"))
            _require(source == name or (source in sources and source in _REVIEWS))
            if source == name:
                sources.append(source)
    return sources


def validate(s):
    """Count distinct requests in this result, including supplied static scores."""
    c._keys(s, ("projection", "rules", "scores", "picks", "reasons"))
    modes = s["projection"]
    _require(type(modes) is list and len(modes) == 3 and all(m in _PROJECTIONS for m in modes))
    sources = _sources(modes, s["rules"])
    c._keys(s["scores"], [] if modes[2] == "limit" else sources)
    for pair in s["scores"].values():
        c._pair(pair, 2)
    picks, reasons = _decisions(s["rules"], s["scores"])
    c._keys(s["picks"], METHODS)
    _require(all(p is None or type(p) is int for p in s["picks"].values()))
    _require(s["picks"] == picks and s["reasons"] == reasons)
    records = [*s["rules"].values(), *(r for pair in s["scores"].values() for r in pair)]
    return c._usage(records)


def rule_usage(s):
    """Subset of validate(s) reused by a second target with identical review requests."""
    return c._usage(list(s["rules"].values()))


def changed(s, name="Revised"):
    _require(name in _REVIEWS)
    return s["rules"].get(name, {}).get("status") in _CHANGED


class _Simulation:
    """CPU integration fixture, only for synthetic inputs."""

    def generate(self, messages, **options):
        data = json.loads(messages[1]["content"])
        if "candidates" in data:
            actions = data["candidates"]
            selected = sorted(actions)[int(data["checks"][-1] == "Is the next step justified?")]
            obj = dict(scores=[4 if a == selected else 1 for a in actions])
        elif "previous" not in data:
            self.initial = data["traces"]
            obj = dict(trace=1, event=1, rule="Is the scope clear?")
        elif "options" in data:
            obj = dict(trace=1, event=1, rule=2)
        elif self.initial == data["traces"]:
            obj = dict(keep=True)
        else:
            obj = dict(trace=1, event=1, rule="Is the next step justified?")
        return dict(text=json.dumps(obj), prompt_ids=[0, 1], generated_ids=[2], finish_reason="eos")


def simulate(views, i, *, baseline=None, target_i=None):
    return run(_Simulation(), views, i, baseline=baseline, target_i=target_i)


def report(results):
    """One judging model and one target stratum. Eligibility and payoffs live upstream."""
    if not results:
        return ["无进入评审的目标对，选择差异不可估。"]
    for row in results:
        validate(row)
    n = len(results)
    projected = Counter(p for row in results for p in row["projection"])
    reused = sum(
        2
        for row in results
        if row["projection"][2] != "limit"
        for name, rec in row["rules"].items()
        if rec["source"] not in (None, name)
    )
    cut = sum(
        rec["finish"] != "eos"
        for row in results
        for rec in [*row["rules"].values(), *(r for pair in row["scores"].values() for r in pair)]
    )
    lines = [
        f"进入评审{n}对。三视图共{3 * n}份，简化工具/仅名/超界 "
        f"{c._fmt(projected['brief'], projected['names'], projected['limit'])}。"
        f"组内复用评分{reused}次，截断{cut}次。",
        "双序有效/稳定单选/选1/双弃/单弃/并列/不稳/无效。末列为双方稳定单选/其中分歧/未选退0后全体分歧，均对Revised。",
    ]
    for method in METHODS:
        reasons = Counter(r["reasons"][method] for r in results)
        pairs = [(r["picks"][method], r["picks"]["Revised"]) for r in results]
        stable = [(a, b) for a, b in pairs if a is not None and b is not None]
        main = c._fmt(
            n - reasons["invalid"],
            reasons["selected"],
            sum(a == 1 for a, b in pairs),
            *(reasons[k] for k in ("abstain", "partial", "tie", "unstable", "invalid")),
        )
        diff = c._fmt(
            len(stable), sum(a != b for a, b in stable), sum((a or 0) != (b or 0) for a, b in pairs)
        )
        lines.append(f"{method} {main}　{diff if method != 'Revised' else '—'}")
    draft = Counter(row["rules"].get("Open", {}).get("status") for row in results)
    lines.append(
        f"初稿提出/不提/非法/未调 {c._fmt(draft['proposed'], draft['none'], draft['invalid'], draft[None])}。"
        "复查保留/改写/新增/撤回/仍无/非法/未调，末列为换版/其中与初稿均单选/其中改选。"
    )
    for method in _REVIEWS:
        statuses = Counter(row["rules"].get(method, {}).get("status") for row in results)
        counts = c._fmt(
            *(statuses[k] for k in ("kept", "revised", "added", "withdrawn", "none", "invalid", None))
        )
        edits = [r["picks"] for r in results if changed(r, method)]
        both = [p for p in edits if p[method] is not None and p["Open"] is not None]
        switches = c._fmt(len(edits), len(both), sum(p[method] != p["Open"] for p in both))
        lines.append(f"{method} {counts}　{switches}")
    lines.append("无效含上游规则失败或超界。引用只验索引。改选不代表改对。")
    return lines
