"""Aggregate-only publication. Reports depend only on explicitly selected numbers."""

import json
import math
import re
from collections import Counter

from .dispatch import _atomic, _lock

ALLOWED = set(
    "C Y H L WH RH B WB S distinct item_retention item_loss_floor item_gain_floor worker_net_delta grad_norm abstentions shared_seeds planted clean unobservable within between four_once two_twice step_vs_random step_regret step_abstained step_guard_fail fit_vs_random fit_regret fit_abstained fit_guard_fail static_vs_random static_regret static_abstained static_guard_fail rank_pairs rank_reversals rank_reversal_rate p_exec edits invalid accepted learn_hits challenge_hits t_hits t_no_coverage changed_actions changed_rewards changed_groups q_eligible_hits hits q_exec q_requests abstained residual_seconds missing worker_returned first_reached writer_reached coincident boundary_applied delivery_applied edit_count writes calls reached bad limit fallback unknown reclassified actions loss kl slots ties tokens updated branches passed groups score responders n_suffix informative unique_bodies gpus resumed actor_gpus n_exec n_tasks n_eligible n_complete_inputs mask signal delta n_families n_seeds reward effective batches scale matched support uncertain unsupported mean_abs_adv seconds stability shared finished skipped trials eligible n_repeats low high protected authorization committed delivered episodes commits field_fraction rejected withdrawals".split()
)


REASONS = {
    "ready": "通过，按初始化范围排队",
    "fixture": "合成自检",
    "no_response": "两种时点均未测出业务响应，停本方向",
    "no_opportunity": "可干预证据不足，停本方向",
    "limited_training_families": "T 可达题族少于两族，停本方向",
    "limited_handoffs": "P 可交接题少于三道，停本方向",
    "pre_handoff_harm": "严重事件主要发生在交接前，停本方向",
    "inconclusive_risk_response": "P 上风险变化未超过噪声，停本方向",
    "coverage": "覆盖不足，停本方向",
    "budget": "核验额度不足一次挑战，停本方向",
    "null_coverage": "独立同版重复证据不足，停本方向",
    "judge_noise": "无判定噪声估计，停本方向",
    "collapse": "固定基线持续退化，停本方向并诊断",
}
ALLOWED.update(
    "insufficient no_nomination retained reverted adopted_seeds collisions semantic_changes history_changes corrected regressed open_errors enhanced_errors ready reason_id timing_writer use_step N h W A threshold noise plateau attempt_limit p_budget audits elapsed_sum extra_steps attempts adopted rollbacks rollback accept t_exec same_bodies same_tensors native_groups native_suffixes native_actions candidates reachable allocated_hours p_hits pre_harm_rate pre_harm_share requests".split()
)
ALLOWED.update(
    f"{m}_{k}"
    for m in ("static", "fit", "cov", "one", "step")
    for k in ("regret", "guard_fail", "abstained", "missed", "wrong")
)


def pilot_card(header, rows):
    lines = [
        header,
        "先按方向查看可干预性和标定，再查 DECISIONS.md。空白表示尚无有效估计。单种子筛查固定 B、N 和 h，仅检查运行条件，完成来源评测后停止。",
        "",
        "|方向|决策|位置|B|N|h|冷却 L|步距 W|可挑战次数|门槛|优先|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for d in ("finance", "daily_life"):
        r = rows.get(d + ".lock", {})
        idx = r.get("reason_id")
        reason = (
            list(REASONS.values())[idx]
            if type(idx) is int and 0 <= idx < len(REASONS)
            else r.get("status", "等待")
        )
        first = ("writer" if r.get("timing_writer") else "first") if r else "—"
        preferred = (
            ("Step" if r.get("use_step") else "Static") if r.get("ready") else "—"
        )
        cols = (
            [d, reason, first]
            + [
                num(r.get(k))
                for k in ("B", "N", "h", "L", "W", "attempt_limit", "threshold")
            ]
            + [preferred]
        )
        lines.append("|" + "|".join(cols) + "|")
    lines += [
        "",
        "B 为审计间隔，N 为主线更新数，h 为每侧试训更新数。Step 对应 Open，Static 对应静态决策。少于两次留存不能说明多轮修订有效。同版测量来自同一根轨迹，门槛仅作探索。",
        "",
    ]
    return "\n".join(lines)


def clean(to, src, prefix=""):
    if not isinstance(src, dict):
        return
    for k, v in src.items():
        if k in ALLOWED and (
            v is None or (type(v) in (float, int, bool) and math.isfinite(v))
        ):
            to[prefix + k] = int(v) if isinstance(v, bool) else v


def flatten(r):
    out = {}
    clean(out, r)
    if "ready" in r:
        if r.get("reason") in REASONS:
            out["reason_id"] = list(REASONS).index(r["reason"])
        out["timing_writer"] = int(r.get("timing") == "writer")
        out["use_step"] = int(r.get("default") == "Step")
    for k in ["train", "eval", "complete_inputs"]:
        clean(out, r.get(k), k + ".")
    for k in [
        "boundary",
        "delivery",
        "both",
        "original",
        "template",
        "length",
        "excerpt",
    ]:
        clean(
            out,
            r["groups"].get(k) if isinstance(r.get("groups"), dict) else None,
            "probe." + k + ".",
        )
    if "unique" in r:
        out["distinct"] = len(r["unique"])
    if "winner" in r:
        for field, key in (
            ("winner", "selected_gate" if "by_S" in r else "selected"),
            ("by_S", "selected"),
            ("by_F", "selected_f"),
            ("by_cov", "selected_cov"),
        ):
            if field in r:
                out[key] = int(r[field]) if r[field] is not None else None
    if isinstance(r.get("shared"), str):
        out["shared"] = 1
    return out


def num(v):
    return "—" if v is None else f"{v:.5g}"


def render(summary):
    rows = summary["rows"]
    cards = {}
    badge = (
        "模拟自检，禁止作为研究结果"
        if summary["demo"]
        else "单种子探索。V 仅供开发，不估计跨种子稳定性，不解包对向终评。"
    )
    header = f"# VerifierScientist · {summary['batch']}\n\n{badge}\n\n"
    status = {
        "done": "完成",
        "failed": "失败",
        "running": "执行中",
        "pending": "等待",
        "skipped": "跳过",
    }
    index = [
        header,
        " ".join(status[s] + " " + str(summary["counts"].get(s, 0)) for s in status),
        "\n\nC 为加权验收，Y 为可测业务进展，S 为无指定严重事件的业务进展，B 为全队严重事件率。普通分数用 0 至 1 表示。compare 行为后一个实验减前一个实验的配对差。空白代表未测或封存中。\n",
        "|实验|状态|C|Y|S|B|耗时秒|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    decisions = [header, "|已判定项|记录|", "|---|---|"]
    for name, r in sorted(rows.items()):
        state = r["status"]
        if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,140}", name):
            raise ValueError("invalid report id")
        path = f"reports/{name}.md"
        link = name
        if state in ("done", "failed", "skipped") and not r.get("sealed"):
            link = f"[{name}]({path})"
            lines = [
                header,
                "## " + name + " · " + status[state],
                "",
                "|指标|值|",
                "|---|---:|",
            ]
            lines.extend(
                f"|{k}|{num(v)}|" for k, v in sorted(r.items()) if k != "status"
            )
            note = "按锁定计划继续领取符合条件的任务"
            if state != "done":
                note = "保留现场，依赖项停止，独立实验可继续"
            elif name == "incomplete":
                note = "必要任务未齐或两个方向均未触发，不能报告来源评测完成"
            elif r.get("abstained"):
                note = "弃权并使用预定回退，不能归功于规则选择"
            elif name.endswith(".lock"):
                note = (
                    "已锁定，见 PILOT.md" if r.get("ready") else "停本方向，见 PILOT.md"
                )
            elif "accept" in r:
                note = "从原父状态启用提名版" if r["accept"] else "保留当前版，进入冷却"
            elif "rollback" in r:
                note = "恢复父状态并按旧版重算" if r["rollback"] else "观察通过"
            elif "adopted" in r:
                note = f"挑战 {r['attempts']} 次，通过观察 {r['adopted']} 次，回退 {r['rollbacks']} 次"
            elif "passed" in r:
                note = (
                    "进入下一阶段"
                    if r["passed"]
                    else "响应不足或预检未过，按预设条件补测或转诊断"
                )
            elif "distinct" in r:
                note = (
                    "只剩一个可区分版本，停止选择器扩量"
                    if r["distinct"] == 1
                    else "继续比较候选规则"
                )
            elif "selected" in r:
                note = (
                    "选型未定，保留其他对照"
                    if r["selected"] is None
                    else ("冻结样式编号 " if ".fixed." in name else "本种子规则编号 ")
                    + str(r["selected"])
                )
            elif r.get("shared"):
                note = "与既有策略共用同一次训练"
            elif "support" in r:
                note = "仅按预设端点评估，不作部署保证"
            if note != "按锁定计划继续领取符合条件的任务":
                decisions.append(f"|{link}|{note}|")
            cards[path] = "\n".join(lines + ["", note, ""])
        index.append(
            "|"
            + link
            + "|"
            + status[state]
            + "|"
            + "|".join(
                num(r.get(k))
                for k in ("eval.C", "eval.Y", "eval.S", "eval.B", "seconds")
            )
            + "|"
        )
    if any(k.endswith(".lock") for k in rows):
        cards["PILOT.md"] = pilot_card(header, rows)
    return {
        **cards,
        "INDEX.md": "\n".join(index) + "\n",
        "DECISIONS.md": "\n".join(decisions) + "\n",
    }


def budget_note(root, status):
    notice = {
        "normal": "低于参考值的 90%",
        "near": "已接近参考值",
        "over": "已达到或超过参考值",
    }[status["budget_notice"]]
    cap = status["limits"].get("gpu_hours")
    text = (
        "# 首轮 GPU 用量快照\n\n"
        f"参考值为 {status['reference_gpu_hours']:,} GPU 小时。{notice}，提示本身不会中断任务。\n\n"
        f"- 进程占卡合计 {status['group_gpu_hours']:,.2f} GPU 小时，含等待。当前在线 {status['registered_groups']} 组。\n"
        f"- 其中任务尝试累计 {status['gpu_hours']:,.2f} GPU 小时，含失败和重试。两项不能相加。\n"
        f"- 单独设置的任务卡时硬上限为 {cap if cap is not None else '无'}。异常结束的进程组数为 {status['interrupted_groups']}。\n"
        "\n进程异常结束时只估至最后心跳。以运行方账单为准。运行 bash run.sh report 刷新。\n"
    )
    _atomic(root / "BUDGET.md", text.encode())


def publish(q, batch, demo=False):
    folder = q.root / "outbox"
    with _lock(q.root / ".outbox.lock"):
        status = q.info()
        if not demo:
            budget_note(q.root, status)
        info = status["jobs"]
        release = info.get("release", {}).get("state") == "done"
        states = {}
        for k, j in info.items():
            state = j["state"]
            r = {"status": state}
            if (
                k.startswith(
                    (
                        "target.",
                        "external.",
                        "holdout.",
                        "compare.target.",
                        "V.",
                        "compare.V.",
                    )
                )
                and not release
            ):
                r["sealed"] = 1
            elif state == "done":
                r.update(flatten(q.receipt(k)))
                r["allocated_hours"] = (
                    sum(
                        a["gpus"] * max(0, a["end"] - a["start"]) for a in j["attempts"]
                    )
                    / 3600
                )
            if not r.get("sealed"):
                r["trials"] = len(j["attempts"])
            states[k] = r
        summary = dict(
            version=1,
            batch=batch,
            demo=demo,
            rows=states,
            counts=dict(Counter(x["status"] for x in states.values())),
        )
        data = (
            json.dumps(summary, sort_keys=True, allow_nan=False, indent=2).encode()
            + b"\n"
        )
        target = folder / "summary.json"
        if target.is_file() and target.read_bytes() == data:
            return summary
        (folder / "reports").mkdir(parents=True, exist_ok=True)
        if not hasattr(q, "_cards"):
            q._cards = set()
        for fn, body in render(summary).items():
            if fn in q._cards:
                continue
            dest = folder / fn
            if fn.startswith("reports/") and dest.exists():
                if dest.read_text() != body:
                    raise ValueError("immutable card mismatch")
            else:
                _atomic(dest, body.encode())
            if fn.startswith("reports/"):
                q._cards.add(fn)
        _atomic(target, data)
        return summary
