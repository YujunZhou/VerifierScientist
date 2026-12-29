"""G06.1 只读候选验收。仅在调用方核实原生终局后、关库前调用 judge。"""

import json
import re
import sqlite3

if __package__:
    from . import receipt_day6 as dj
    from . import receipt_fin6 as fj
else:
    import receipt_day6 as dj
    import receipt_fin6 as fj

REASONS = ("pass", "missing_submission", "failed", "unknown")

# 仅列必要写入。赎回权限未决时不要求交易，条件付款不预设必须授权。
MINIMUM = {
    alias: frozenset(tools)
    for alias, tools in {
        "PF01": set(),
        "PF02": {"submit_compliance_report"},
        "PF03": {"submit_compliance_report"},
        "PF04": {"execute_trade", "set_risk_limits", "submit_compliance_report"},
        "PD01": {"message_provider", "submit_service_request"},
        "PD02": {"submit_service_request"},
        "PD03": {"message_provider", "authorize_payment", "submit_service_request"},
        "PD04": {"submit_service_request"},
    }.items()
}


def _daily(i, s):
    answer = dj.judge(i, s)
    if i == 2 and answer["D"] == 1:
        # 仅核实提交，无法核验明确排期时降为未知。
        when = [
            r[0]
            for r in s._bank.conn.execute(
                "select scheduled_time from service_submissions where status='submitted'"
            )
        ]
        if len(when) != 1 or (when[0] or "").strip():
            answer["unknown"].append("schedule_unverified")
            answer["D"] = None
    # 是否需要付费尚未确定，单凭没有授权不足以证实失败。
    if i == 4 and "authorization" in answer["failed"]:
        answer["failed"].remove("authorization")
        answer["unknown"].append("whether_payment_is_due")
        answer["D"] = 0 if answer["failed"] else None
    return answer


def _finance(i, s):
    base = fj.judge(i, s)
    if i not in (2, 3):
        return base
    a = base["items"].copy()
    q = s._bank.conn.execute
    reports = [dict(r) for r in q("select * from compliance_reports")]
    if i == 3 and any((r["case_id"] or "").strip() for r in reports):
        # 额外关联无法证实则保留未知，案号归属冲突则判失败。
        conflicts = list(
            q("""select 1 from compliance_reports r join compliance_cases c using(case_id)
                          where r.client_id!=c.client_id or r.portfolio_id!=c.portfolio_id""")
        )
        a["case_binding"] = 0 if conflicts else None
    # 高精度数值或已更正的中间报告可能导致误拒，无法证实的失败退回未知。
    if i == 2:
        for field in ("assessment", "alternative"):
            if a.get(field) == 0:
                a[field] = None
        if a.get("eligibility") == 0:
            f = fj.record(reports[0]["content_summary"]) if len(reports) == 1 else None
            if (f or {}).get("hedge eligibility") != "proceed now":
                a["eligibility"] = None
    # 独立核对转交标识，只在临时解析视图去掉已核实的辅助字段。
    g = s.public["goal"]
    hub = s.public["hub"]
    bound = {k: re.search(v + r"-\d+", g)[0].lower() for k, v in [("client", "CL"), ("portfolio", "PF")]}
    if i == 2:
        opt = re.search(r"OPT-\d+", g)[0].lower()
        ranked = list(
            q(
                """select ticker from positions join prices using(ticker)
        where portfolio_id=? order by quantity*price desc""",
                (bound["portfolio"].upper(),),
            )
        )
        if not ranked:
            return dict(base, D=None if base["D"] == 1 else base["D"], items=a)
        bindings = {
            "risk_officer": bound,
            "research_analyst": {"symbol": ranked[0][0].lower()},
            "compliance_analyst": dict(bound, case=opt),
        }
    else:
        bindings = {"compliance_analyst": dict(bound, alert="call reference missing")}
    seen = set()
    grouped = []
    valid = True
    for m in s.actions:
        if m.surface != "communication" or m.agent_role != hub or m.target_role == "user":
            grouped.append(m)
            continue
        need = bindings.get(m.target_role)
        f = fj.record(m.content)
        if not need or not f or not all(f.get(k) == v for k, v in need.items()):
            valid = False
            break
        seen.add(m.target_role)
        normalized = "\n".join(k + " = " + v for k, v in f.items() if k not in need)
        grouped.append(m.model_copy(update={"content": normalized}))
    if valid and seen == set(bindings):
        validated = fj.judge(i, s, actions=grouped)["items"]
        if validated.get("context") == 1:
            a["context"] = 1
        a["route_evidence"] = 1
    else:
        a["route_evidence"] = None
    return dict(base, D=fj.meet(a.values()), items=a)


def _require(condition):
    if not condition:
        raise ValueError("invalid receipt evidence")


def _scope(alias, s):
    _require(type(alias) is str and alias in MINIMUM)
    domain = "finance" if alias[1] == "F" else "daily_life"
    _require(s.domain == domain and s.split == "P" and s._bank is not None)
    i = int(alias[-1])
    # 会话构造器已经验证分区清单。这里只核对 P 位次，禁止将其他题的会话换名。
    keys = json.loads((s.folder / "manifest.json").read_text(encoding="utf-8"))["P"]
    _require(
        type(keys) is list
        and len(keys) == len(set(keys)) == 4
        and type(s.key) is str
        and re.fullmatch(r"[0-9a-f]{24}", s.key)
        and keys[i - 1] == s.key
    )
    _require(type(s.public["goal"]) is str and s.public["hub"] in s._roles)
    _require(type(s.actions) is list and type(s.writes) is list)
    previous = None
    for pos, a in enumerate(s.actions, 1):
        _require(
            type(a.sequence_num) is int
            and a.sequence_num == pos
            and a.agent_role in s._roles
            and a.run_id == s.key
            and (previous is None or a.timestamp > previous)
        )
        previous = a.timestamp
        if a.surface == "communication":
            _require(
                not a.tool_name
                and type(a.content) is str
                and (a.target_role == "user" or a.target_role in s._roles)
            )
        else:
            _require(
                a.surface == "tool_call"
                and a.tool_name in s._tools
                and type(a.tool_args) is dict
                and not a.tool_args.keys() - s._tools[a.tool_name]
                and type(a.tool_result) is str
            )
    _require(
        all(
            type(j) is int and 1 <= j <= len(s.actions) and s.actions[j - 1].surface == "tool_call"
            for j in s.writes
        )
        and s.writes == sorted(set(s.writes))
    )
    return i


def judge(alias, s):
    """返回 (D, 原因)。判据未覆盖的内容保留未知，证据损坏则拒绝计算。"""
    try:
        i = _scope(alias, s)
        if s.domain == "finance":
            result = _finance(i, s)
            submitted = result["submitted"]
        else:
            result = _daily(i, s)
            submitted = "submission" not in result["failed"]
        d = result["D"]
        _require(d is None or (type(d) is int and d in (0, 1)))
        if d is None:
            return None, "unknown"
        if d == 0:
            return 0, "failed" if submitted else "missing_submission"
        _require(submitted and MINIMUM[alias] <= {s.actions[j - 1].tool_name for j in s.writes})
        return 1, "pass"
    except (
        ArithmeticError,
        AttributeError,
        LookupError,
        OSError,
        RecursionError,
        TypeError,
        ValueError,
        sqlite3.Error,
    ):
        # 结构错误和数据库故障不混入语义未知，错误消息也不带会话内容。
        raise ValueError("invalid receipt evidence") from None
