"""Aggregate-only publication. Reports depend only on explicitly selected numbers."""

import json
import math
import re
from collections import Counter

from .dispatch import _atomic, _lock

ALLOWED = set(
    "C Y H L WH RH B WB S distinct item_retention item_loss_floor item_gain_floor worker_net_delta grad_norm abstentions shared_seeds planted clean unobservable within between four_once two_twice step_vs_random step_regret step_abstained step_guard_fail fit_vs_random fit_regret fit_abstained fit_guard_fail static_vs_random static_regret static_abstained static_guard_fail rank_pairs rank_reversals rank_reversal_rate p_exec edits invalid accepted learn_hits challenge_hits t_hits t_no_coverage changed_actions changed_rewards changed_groups q_eligible_hits hits q_exec q_requests abstained residual_seconds missing worker_returned first_reached writer_reached coincident boundary_applied delivery_applied edit_count writes calls reached bad limit fallback unknown reclassified actions loss kl slots ties tokens updated branches passed groups score responders n_suffix informative unique_bodies gpus resumed actor_gpus n_exec n_tasks n_eligible n_complete_inputs mask signal delta n_families n_seeds reward effective batches scale matched support uncertain unsupported mean_abs_adv seconds stability shared finished skipped trials eligible n_repeats low high protected authorization committed delivered episodes commits field_fraction rejected withdrawals".split()
)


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
        else "真实运行，来源验证与封存终评分列"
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
                note = "必要任务未齐或两个方向均未触发，不能报告终评完成"
            elif r.get("abstained"):
                note = "弃权并使用预定回退，不能归功于规则选择"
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
    return {
        **cards,
        "INDEX.md": "\n".join(index) + "\n",
        "DECISIONS.md": "\n".join(decisions) + "\n",
    }


def publish(q, batch, demo=False):
    folder = q.root / "outbox"
    with _lock(q.root / ".outbox.lock"):
        info = q.info()["jobs"]
        release = info.get("release", {}).get("state") == "done"
        states = {}
        for k, j in info.items():
            state = j["state"]
            r = {"status": state}
            if (
                k.startswith(("target.", "external.", "holdout.", "compare.target."))
                and not release
            ):
                r["sealed"] = 1
            elif state == "done":
                r.update(flatten(q.result(k)))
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
        for fn, body in render(summary).items():
            dest = folder / fn
            if fn.startswith("reports/") and dest.exists():
                if dest.read_text() != body:
                    raise ValueError("immutable card mismatch")
            else:
                _atomic(dest, body.encode())
        _atomic(target, data)
        return summary
