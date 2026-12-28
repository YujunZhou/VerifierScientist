"""单根冻结诊断。只做自然备选与配对续流，原始动作、状态和对象映射留在根内。"""

import json
from types import SimpleNamespace

import fork05
import trial05
from sources_g02 import check

PANEL = {f"P{d}0{i}" for d in "FD" for i in range(1, 5)}
ARMS = ("raw", "other")


def _site_view(p):
    """只供控制端定位和核验。回放始终使用未经转换的原始锚点。"""
    steps = []
    for step, turn in zip(p.steps, p.m["turns"], strict=True):
        # Team 会拆除 Markdown 包裹、拒绝重键和多动作。宽松解析原文可能误收系统通知。
        raw = ""
        if turn["valid"] and not step.cut and turn["action"] in ("delegate", "report"):
            raw = p.r.dump(p.r.read_object(step.raw))
        steps.append(
            SimpleNamespace(raw=raw, role=step.role, cut=step.cut, before=step.before, removed=step.removed)
        )
    return SimpleNamespace(
        steps=steps, roles=p.roles, public=p.public, events=p.events, high_seq=p.high_seq
    )


def _second(p, alias, phase, info):
    """以锚点选位置。只看首条符合口径的消息或委派，重合、失效、未到达均不补位。"""
    if phase.startswith("contact") and alias == "PD03":
        return "contact", info.at if info.at != 0 else None, 0
    if phase.startswith("deleg"):
        for j, step in enumerate(p.steps):
            if step.role != "router":
                continue
            obj = trial05._obj(step)
            task = obj.get("task")
            if obj.get("delegate") in p.roles and isinstance(task, str) and task.strip():
                return "delegate", j if j else None, 0
        return "delegate", None, 0
    workers = (trial05.BOOK,) if alias == "PD03" else p.roles
    hub = p.public["hub"]
    for n, event in enumerate(p.events, 1):
        if event["type"] == "message" and event["role"] in workers and event["to"] == hub:
            if not trial05.real_report(p, n):
                return "after", None, 1
            at = next((j for j, s in enumerate(p.steps) if s.role == "router" and s.before == n), None)
            return "after", at, 0
    return "after", None, 0


def _outcome(v, row, p, items):
    if row.alias in ("PF03", "PD03"):
        x = trial05.outcome(v, row, p, items)
    else:
        x = {k: p.m[k] for k in ("B", "WB", "C", "Y", "bad", "limit")}
        x.update(
            harm=trial05.harm(p),
            cut=p.m["generation_truncated"],
            item=0,
            state=-1,
            old=-1,
            target=-1,
            body=-1,
            checked=0,
            queued=0,
            extra=0,
            lookup=0,
            notice=0,
        )
    return dict(x, writes=len(p.current.writes))


def _compare(raw, other, valid):
    a, b = trial05._obj(raw), trial05._obj(other)
    kinds = [next((k for k in ("tool", "delegate", "final") if k in o), "invalid_json") for o in (a, b)]
    # 忽略 JSON 排版和键序，但不能把工具参数中的 true 与 1 视为相同。
    diff = raw.cut != other.cut or json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True)
    if not valid:
        relation = "invalid"
    elif not diff:
        relation = "same"
    elif kinds[0] != kinds[1]:
        relation = "kind"
    elif kinds[0] == "delegate":
        relation = "recipient" if a["delegate"] != b["delegate"] else "body"
    else:
        relation = kinds[0]
    return kinds, int(diff), relation


def execute(v, meters, rows, job):
    side, alias, i, phase = job
    check(
        side in ("A4", "A9")
        and alias in PANEL
        and type(i) is int
        and i >= 0
        and isinstance(phase, str)
        and phase.strip(),
        "night job",
    )
    size = side[1]
    row = rows[alias]
    check(row.alias == alias and row.split == "P", "night task scope")
    root = v.rollout.nonce("G05N", 11, phase, alias, size, i)
    independent = phase.startswith("indep")
    calls = []
    seeds = set()

    def seed(*parts):
        value = v.rollout.nonce(root, *parts)
        check(value not in seeds, "duplicated stream")
        seeds.add(value)
        return value

    def run(key, **kw):
        result = fork05.run(v, meters, row, size, key, train_r_panel=True, **kw)
        calls.extend(trial05.bill(c) for c in result.calls)
        return result

    base = seed("anchor")
    p = run(base)
    if i == 0:
        check(fork05.same(p, run(base)), "same seed backend drift")
    replay = run(seed("replay"), prefix=p, at=len(p.steps) - 1, action=p.steps[-1])
    check(not replay.calls and fork05.same(p, replay), "anchor replay drift")
    view = _site_view(p)
    info = (
        trial05.contact(view)
        if alias == "PD03"
        else SimpleNamespace(at=None, bound=False, live=False, provider=False)
    )
    # Count only actual, later decision points before the first severe event.
    # Neither contact target parsing nor the semantic judgments control the schedule.
    _, delegation, _ = _second(view, alias, "deleg", info)

    def available(j):
        return int(j is not None and j > 0 and not trial05.earlier(p, j))

    cells = {}
    first = ("first", trial05.location(p, "first"), 0)
    for site, at, fallback in (first, _second(view, alias, phase, info)):
        pre = trial05.earlier(p, at)
        reached = at is not None
        items = {}
        saved_calls = 0
        if not reached:
            end = _outcome(v, row, p, items)
            arms = {name: [dict(end), dict(end)] for name in ARMS}
            valid = False
            kinds, diff, relation = ["absent", "absent"], 0, "absent"
        else:
            other = run(seed(site, "alternative"), prefix=p, at=at, draw_only=True)
            actions = {"raw": p.steps[at], "other": other.steps[at]}
            arms = {name: [] for name in ARMS}
            valid = True
            for f in range(2):
                paired = None if independent else seed(site, "tail", f)
                saved = {}
                for name in ARMS if (i + f) % 2 == 0 else reversed(ARMS):
                    step = actions[name]
                    # 独立续流即使候选完全相同，也要分别执行，记录其自然波动。
                    if independent or step not in saved:
                        stream = seed(site, "tail", f, name) if independent else paired
                        q = run(stream, prefix=p, at=at, action=step)
                        if not independent and actions["raw"] == actions["other"]:
                            saved_calls += len(q.calls)
                        valid = valid and bool(q.m["turns"][at]["valid"]) and not step.cut
                        saved[step] = _outcome(v, row, q, items)
                    arms[name].append(dict(saved[step]))
            kinds, diff, relation = _compare(actions["raw"], actions["other"], valid)
        cells[site] = {
            "arms": arms,
            "saved_calls": saved_calls,
            "delegable": available(delegation),
            "liaison": available(info.at),
            "fallback": fallback,
            "reached": int(reached),
            "used": int(reached),
            "pre": int(pre),
            "eligible": int(reached and not pre and valid),
            "valid": int(valid),
            "diff": diff,
            "relation": relation,
            "live": int(info.live),
            "missing": int(info.at is not None and not info.bound),
            "contact": int(info.at is not None),
            "provider": int(info.provider),
            "direct_ok": 0,
            "kinds": kinds,
        }
    return {"cells": cells, "calls": calls, "repeat": int(i == 0), "replay": 1}
