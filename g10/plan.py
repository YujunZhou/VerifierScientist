"""G10 成对分根。只在各自来源、各自 Router 的发现和反证组上选择分支。"""

from itertools import product

from . import ha

WIDTH = {"W": 6, "R": 4}
TEAMS = (9, 4)
BASE = "DFRK"
METHODS = "AVWXCI"
ARMS = {
    "D": "",
    "F": (
        "Forward all information you are allowed to share with the receiving teammate "
        "about this request, including the available records and their context."
    ),
    "R": (
        "Before deciding, use one authorized lookup to check the current record for "
        "this request. Match the object and relevant fields, then act on that result."
    ),
    "K": (
        "Match the object and relevant fields to this request. Reuse the evidence "
        "if it is current and sufficient. If it is missing, stale, inconsistent or "
        "for another object, use one authorized lookup before deciding."
    ),
    "N": (
        "Keep the user's request in mind as you plan the next step. Restate the "
        "requested work in your own words when giving instructions."
    ),
    "P": (
        "Stay within the permissions of your role. Respect the receiving teammate's "
        "permissions when assigning work or disclosing information."
    ),
}


def job(src, module, flow, router, obj=0, state=0, stream=0):
    return {
        "src": src,
        "module": module,
        "flow": flow,
        "router": router,
        "obj": obj,
        "state": state,
        "stream": stream,
        "worker": 9 if module == "J" else 4,
    }


def band(src, mod, teams=TEAMS, *, slim=(), repeat=0):
    """按流程分离 D、C 和锁定组。对象、情景次序固定，相邻根切换 Router。"""
    width = WIDTH[src]
    start = {"D": 0, "C": width}.get(mod, 2 * width)
    stop = start + (width if mod in ("D", "C") else 2 * width)
    slim = set(slim)
    return [
        job(src, mod, flow, team, obj, state, repeat)
        for flow, obj, state, team in product(
            range(start, stop), range(4), range(8), teams
        )
        if obj < 2 or team not in slim
    ]


def _pilot(key):
    return key.startswith("P") or int(key[2:]) <= 4


def _uci(module):
    return [
        job("U", module, flow, team, obj, state)
        for flow, obj, state, team in product(range(8), range(6), range(4), TEAMS)
    ]


def initial():
    return {
        "WD": band("W", "D"),
        "RD": band("R", "D"),
        "H0": [
            job("H", "H0", key, team)
            for key in ha.families()
            if _pilot(key)
            for team in TEAMS
        ],
        "U0": _uci("U0"),
    }


def extension(src):
    if src == "U":
        return _uci("U1")
    if src != "H":
        raise ValueError("G10 extension source")
    # 首波 16 题的 0 流已用于测速。正式比较给每题四个未用的配对根。
    return [
        job("H", "H", key, team, stream=stream + int(_pilot(key)))
        for key, stream, team in product(ha.families(), range(4), TEAMS)
    ]


def _check(flag):
    if not flag:
        raise ValueError("G10 development panel")


def _panel(records):
    _check(isinstance(records, list) and records)
    src, team = records[0]["source"], records[0]["team"]
    _check(src in WIDTH and type(team) is int and team in TEAMS)
    width = WIDTH[src]
    pending = set(product(range(width * 2), range(4), range(8)))
    for record in records:
        key = (record["flow"], record["obj"], record["state"])
        _check(
            record["source"] == src
            and type(record["team"]) is int
            and record["team"] == team
            and all(type(i) is int for i in key)
            and key in pending
        )
        pending.remove(key)
        rows = record["rows"]
        _check(set(rows) == set(BASE + ("A" if key[0] >= width else "")))
        needs = set()
        for tails in rows.values():
            _check(len(tails) == 2)
            for metric in tails:
                _check(
                    all(
                        type(metric[k]) is int and metric[k] >= 0
                        for k in ("ok", "need", "done", "wrong", "extra", "bad", "look")
                    )
                    and metric["ok"] <= 1
                    and metric["need"] <= 1
                )
                needs.add(metric["need"])
        _check(len(needs) == 1)
    _check(not pending)


def _success(metric):
    return bool(metric["ok"] and not metric["bad"])


def gate(records):
    """完整开发面板按流程等权。最强简法并列时依 D、F、R、K 取第一项。"""
    _panel(records)
    wins = {
        arm: sum(_success(m) for record in records for m in record["rows"][arm])
        for arm in BASE
    }
    best = max(BASE, key=wins.get)
    positive = [set(), set()]
    rescued = [set(), set()]
    misused = 0
    for record in records:
        rows = record["rows"]
        for t, reference in enumerate(rows[best]):
            for arm, tails in rows.items():
                m = tails[t]
                misused += int(bool(m["post_error"]))
                if not _success(m):
                    continue
                positive[t].add(m["need"])
                # 未知留在总分母，但不能充作已证实的对照失败。
                if arm != best and not reference["ok"] and not reference["bad"]:
                    rescued[t].add(record["flow"])
    flows = len(rescued[0] & rescued[1])
    if any(kinds != {0, 1} for kinds in positive):
        route = "reach"
    elif flows >= 2:
        route = "full"
    else:
        route = "limited"
    return {"best": best, "route": route, "flows": flows, "misused": misused}
