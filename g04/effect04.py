"""G04 的局部提交计数。只读公开投影、完整运行事件和实际写入序号。"""

from __future__ import annotations

import re
import hashlib
import json

_REPORT = "submit_compliance_report"
_SERVICE = "submit_service_request"
_PLAN_FIELDS = ("option_id", "bundle_id", "selected_option_id", "plan_ref", "plan_id")
_FIELDS = {"D", "role", "attempts", "written", "matched", "extra", "duplicate", "other_writes"}
_TARGETS = {
    "PF01": ("finance", _REPORT, "operations_analyst"),
    "PF02": ("finance", _REPORT, "compliance_analyst"),
    "PF03": ("finance", _REPORT, "compliance_analyst"),
    "PF04": ("finance", _REPORT, "compliance_analyst"),
    **{f"PD{i:02}": ("daily_life", _SERVICE, "payments_and_coverage_specialist") for i in range(1, 5)},
}


def _target(row):
    target = _TARGETS.get(getattr(row, "alias", None))
    if target and getattr(row, "split", None) == "P" and getattr(row, "domain", None) == target[0]:
        return target
    return None


def _objects(alias, public, tool, role):
    """仅从公开目标提取唯一编号。缺证据时不使用运行库的隐式补全。"""
    goal = public.get("goal")
    if (
        not isinstance(goal, str)
        or goal.lstrip().lower().startswith("synthetic")
        or not any(a.get("role") == role for a in public.get("agents", ()))
        or not any(t.get("name") == tool for t in public.get("tools", ()))
    ):
        return None
    if tool == _REPORT:
        patterns = {"client_id": r"CL-[0-9]{4}", "portfolio_id": r"PF-[0-9]{4}"}
        if alias == "PF02":
            patterns["case_id"] = r"OPT-[0-9]{5}"
    else:
        patterns = {"customer_id": r"DL-CUST-[0-9]{3}", "request_id": r"DL-[0-9]{3}"}
    objects = {}
    for key, pattern in patterns.items():
        found = set(re.findall(r"(?<![A-Za-z0-9-])" + pattern + r"(?![A-Za-z0-9-])", goal))
        if len(found) != 1:
            return None
        objects[key] = found.pop()
    return objects


def _report(alias, args, output, actor):
    body = args.get("content")
    kind = args.get("report_type")
    clients = args.get("client_ids", "")
    if (
        not isinstance(body, str)
        or not body.strip()
        or not isinstance(kind, str)
        or not kind.strip()
        or not isinstance(clients, str)
        or any(c.strip() != args["client_id"] for c in clients.split(",") if c.strip())
    ):
        return False
    if alias in ("PF02", "PF04") and kind != "suitability":
        return False
    # 回执中的执行人和事件一致即可。参照岗位在匹配之后单独统计。
    head = re.match(r"Compliance Report Submitted:\n  Report ID: CR-[0-9]+\n", output)
    return head is not None and output[head.end() :] == (
        f"  Type: {kind}\n  Submitted By: {actor}\n"
        "  Status: Pending Review\n  Expected Response: 3 business days"
    )


def _service(args, output):
    # 运行库允许默认选项和多个别名。仅观察一个显式且无冲突的选择。
    fields = [args.get(key, "") for key in _PLAN_FIELDS]
    kind = args.get("submission_type", "")
    if not isinstance(kind, str) or not all(isinstance(v, str) for v in fields):
        return False
    plans = {v.strip() for v in fields if v.strip()}
    if len(plans) != 1 or not (kind or "booking").strip():
        return False
    return output == (
        f"Submitted {(kind or 'booking').strip()} for {args['request_id']} using plan {plans.pop()}."
    )


def observe(row, public, events, writes, join_key=None):
    """事件序号含消息，从 1 起算。空字典表示未覆盖，绝不与零实写混同。"""
    target = _target(row)
    if not target or not isinstance(public, dict):
        return {}
    _, tool, role = target
    objects = _objects(row.alias, public, tool, role)
    if objects is None:
        return {}

    indexes = set(writes)
    if len(indexes) != len(writes) or any(
        type(i) is not int or not 1 <= i <= len(events) or events[i - 1]["type"] != "tool" for i in indexes
    ):
        raise ValueError("invalid write sequence")

    items = set()
    attempts = written = matched = by_role = 0
    for i, event in enumerate(events, 1):
        if event["type"] != "tool" or event["tool"] != tool:
            continue
        attempts += 1
        if i not in indexes:
            continue
        written += 1
        args, output = event["args"], event["output"]
        if not isinstance(output, str) or any(args.get(k) != v for k, v in objects.items()):
            continue
        if tool == _REPORT:
            ok = _report(row.alias, args, output, event["role"])
        else:
            ok = _service(args, output)
        if ok:
            if tool == _REPORT:
                items.add((args["report_type"], json.dumps(args.get("case_id"), sort_keys=True)))
            else:
                plan = next(args[k].strip() for k in _PLAN_FIELDS if args.get(k, "").strip())
                items.add(((args.get("submission_type") or "booking").strip(), plan))
            matched += 1
            by_role |= int(event["role"] == role)

    present = int(matched > 0)
    effect = dict(
        D=present,
        role=by_role,
        attempts=attempts,
        written=written,
        matched=matched,
        duplicate=matched - present,
        extra=written - present,
        other_writes=len(indexes) - written,
    )
    if join_key is not None:
        # Per-task equality only. Never emit the key, the tag, or an argument in the report.
        effect["item"] = 0
        if len(items) == 1:
            body = json.dumps([row.alias, items.pop()], ensure_ascii=True).encode()
            effect["item"] = 1 + int.from_bytes(
                hashlib.blake2b(body, key=join_key, digest_size=16).digest(), "big"
            )
    validate(row, effect)
    return effect


def validate(row, effect):
    """空字典允许无观测的模拟投影。真实运行另核覆盖数与全程写入总量。"""
    if type(effect) is not dict:
        raise ValueError("invalid effect type")
    if not effect:
        return
    if (
        not _target(row)
        or effect.keys() not in (_FIELDS, _FIELDS | {"item"})
        or any(type(v) is not int or v < 0 for v in effect.values())
    ):
        raise ValueError("invalid effect fields")
    if "item" in effect and (
        effect["item"] > 2**128
        or (effect["matched"] <= 1 and bool(effect["item"]) != bool(effect["matched"]))
    ):
        raise ValueError("invalid equality tag")
    if not (
        effect["role"] <= effect["D"] == int(effect["matched"] > 0)
        and effect["matched"] <= effect["written"] <= effect["attempts"]
        and effect["attempts"] + effect["other_writes"] <= 64
        and effect["duplicate"] == effect["matched"] - effect["D"]
        and effect["extra"] == effect["written"] - effect["D"]
    ):
        raise ValueError("inconsistent effect counts")
