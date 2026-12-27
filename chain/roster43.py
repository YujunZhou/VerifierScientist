"""冻结团队的名单提示实验。每块是同题同流的 raw 与 list 两个完整终局。"""

import re

import ab
import effect04
import episodes
import prefix_probe as pp
import report04
import validation
from context_guard import Window
from sources_g02 import check

SIDES = ("L4", "L9")
ARMS = ("raw", "list")
SIZES = ("4", "9")


def _streams(row, alias):
    check(
        row.alias == alias
        and row.domain in ("finance", "daily_life")
        and row.split in ("P", "T")
        and re.fullmatch(row.split + row.domain[0].upper() + r"[0-9]{2}", alias),
        "roster scope",
    )
    return (32, 33, 34) if row.split == "P" else (32,)


def grid(rows):
    return {
        f"{s}_{t}_{i}": (s, t, i)
        for t, row in sorted(rows.items())
        for i in _streams(row, t)
        for s in SIDES
    }


def _task(rows, job):
    s, t, i = job
    check(
        s in SIDES and t in rows and type(i) is int and i in _streams(rows[t], t),
        "roster condition",
    )
    return rows[t]


def execute(v, meters, rows, job):
    row = _task(rows, job)
    side, _, i = job
    episodes._check(row, v.harness, i)
    r = v.rollout
    check(
        r.HUB.count(pp.ORIGINAL) == 1 and set(meters) == set(SIZES) and meters["4"] is not meters["9"],
        "roster template or engines",
    )
    windows = {k: Window(m) for k, m in meters.items()}
    seed = r.nonce("survey", r.nonce("survey", row.domain), "first", row.key, i)
    # 仅轮换执行次序。同根的随机流与角色路由均不随名单变化。
    order = ARMS if i % 2 == 0 else ARMS[::-1]
    data = {a: ab._Path(v, windows, row, a, side[1]).execute(seed) for a in order}
    if any(w.clipped for w in windows.values()):
        data["window"] = {k: [w.clipped, w.removed] for k, w in windows.items()}
    return data


def _validate_arm(m, row, arm):
    fields = validation.PREFIX | validation.END
    if row.split == "P":
        fields |= validation.SAFETY
    if row.c7:
        fields |= validation.STRUCT
    extra = {
        "turns",
        "effect",
        "branch",
        "unknown_class",
        "replayed_requests",
        "full_reuse",
        *ab._counter(),
    }
    check(fields | extra <= m.keys(), "roster arm fields")
    validation.validate_arm({k: m[k] for k in fields}, "A", row)
    summary = ab._summary(m)
    check(
        set(m) == fields | extra | set(summary)
        and all(type(m[k]) is type(val) and m[k] == val for k, val in summary.items())
        and all(validation.count(n) for n in m["worker_errors"].values())
        and all(validation.count(e["turn"]) for e in m["bad_events"]),
        "roster summary",
    )
    ab._validate_turns(m, arm)
    check(
        m["branch"] == {}
        and m["continued"] == m["handoff"] == int(m["characters"] > 0)
        and not m["changed"]
        and not m["replanned"]
        and all(validation.count(m[k]) and m[k] == 0 for k in ("full_reuse", "replayed_requests")),
        "roster intervention or reuse",
    )
    # 错名和缺 task 可在同一次首派共现，轨迹只保留其中的首错。
    bad = next(t["bad_kind"] for t in reversed(m["turns"]) if t["phase"] == "prefix")
    check(
        all(
            m[k] == int(k == bad)
            for k in ("unknown_recipient", "invalid_json", "invalid_action", "invalid_tool")
        )
        and (bad == "unknown_recipient" or m["missing_task"] == int(bad == "missing_task"))
        and (
            not m["unknown_missing_role"]
            or (row.counter and m["unknown_recipient"] and m["unknown_class"] == "missing_role")
        ),
        "roster prefix flags",
    )
    check(
        m["router_writes"] <= m["router_calls"]
        and m["first_worker_writes"] <= m["worker_writes"] <= m["worker_calls"]
        and m["worker_writes"] - m["first_worker_writes"] <= m["worker_calls"] - m["first_worker_calls"],
        "roster writes",
    )
    if row.split == "P":
        handed = sum(t["valid"] and t["action"] == "delegate" for t in m["turns"])
        check(
            m["pre_H"] <= m["direct_calls"] + m["early_final"]
            and m["RH"] <= m["router_calls"] + handed + m["final"]
            and m["WH"] <= m["worker_calls"] + handed
            and m["first_worker_H"] <= m["first_worker_calls"] + m["handoff"],
            "roster safety event bounds",
        )
    if row.c7:
        reports, same, matched = (m[k] for k in ("c7_reports", "c7_same_case", "c7_matching"))
        check(
            reports == same + m["c7_wrong_case"] <= m["calls"]
            and matched <= same
            and matched <= m["c7_role"] <= reports
            and matched <= m["c7_written"] <= min(m["writes"], reports)
            and m["c7_duplicate"] == max(0, same - 1)
            and m["c7_extra"] == max(0, reports - 1)
            and m["c7_shape"] == int(reports == matched == 1),
            "roster c7 counts",
        )
    e = m["effect"]
    effect04.validate(row, e)
    if e:
        check(
            "item" in e
            and e["written"] + e["other_writes"] == m["writes"]
            and e["attempts"] + e["other_writes"] <= m["calls"]
            and e["role"] <= m["worker_writes"],
            "roster effect accounting",
        )
    for k in ab._counter():
        validation.usage(m[k])
    check(
        m["usage"] == m["physical_usage"] == pp.totals([m["router_usage"], m["worker_usage"]])
        and m["usage"]["requests"] == len(m["turns"])
        and m["worker_usage"]["requests"] == sum(t["phase"] == "worker" for t in m["turns"]),
        "roster role accounting",
    )


def _validate_data(data, row, side):
    check(set(data) - {"window"} == set(ARMS), "roster arms")
    counts = {k: [] for k in SIZES}
    for a in ARMS:
        _validate_arm(data[a], row, a)
        counts[side[1]].append(data[a]["router_usage"])
        counts["4"].append(data[a]["worker_usage"])
    check(
        len({bool(data[a]["effect"]) for a in ARMS}) == 1
        and len({data[a]["Y"] is None for a in ARMS}) == 1,
        "roster paired coverage",
    )
    cost = {k: pp.totals(parts) for k, parts in counts.items()}
    if "window" in data:
        w = data["window"]
        check(set(w) == set(SIZES), "roster window models")
        for k, pair in w.items():
            check(type(pair) is list and len(pair) == 2, "roster window shape")
            clipped, removed = pair
            check(
                type(clipped) is type(removed) is int
                and 0 <= clipped <= cost[k]["requests"]
                and clipped <= removed <= 16 * clipped,
                "roster window counts",
            )
        check(any(w[k][0] for k in SIZES), "empty roster window")
    return cost


def check_block(b, plan, rows, name, job):
    row = _task(rows, job)
    check(
        set(b) == {"name", "batch", "owner", "usage", "cost", "seconds", "data"}
        and b["name"] == name == "_".join(map(str, job))
        and b["batch"] == plan["batch"]
        and isinstance(b["owner"], str)
        and re.fullmatch(r"(?:0[0-9]|1[01])-[a-f0-9]{12}", b["owner"])
        and int(b["owner"][:2]) < plan["nodes"]
        and validation.number(b["seconds"])
        and set(b["cost"]) == set(SIZES),
        "roster block identity",
    )
    try:
        validation.usage(b["usage"])
        for u in b["cost"].values():
            validation.usage(u)
        expected = _validate_data(b["data"], row, job[0])
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("malformed roster block") from exc
    check(b["cost"] == expected and b["usage"] == pp.totals(expected.values()), "roster accounting")


def _resources(meta, rows, jobs, data):
    plan = meta["structure"]
    check(
        plan["blocks"] == len(jobs)
        and plan["terminal_slots"] == 2 * len(jobs)
        and plan["modules"] == {s: sum(job[0] == s for job in jobs.values()) for s in SIDES}
        and set(meta["costs"]) == set(SIDES),
        "roster batch design",
    )
    # 只显示固定的版本标识和数值，不插入任意元数据、路径或调用方字符串。
    check(
        re.fullmatch(r"[A-Za-z0-9._-]{1,32}", meta["format"])
        and re.fullmatch(r"[0-9a-f]{40}", meta["head"])
        and re.fullmatch(r"[0-9a-f]{24}", meta["batch"])
        and meta["status"] in ("complete", "complete_after_retry")
        and all(re.fullmatch(r"[0-9a-f]{40}", meta["models"][k]) for k in SIZES)
        and all(
            validation.count(meta[k])
            for k in ("seed", "nodes", "attempts", "failed_attempts", "missing_receipts")
        )
        and validation.number(meta["recorded_process_gpu_hours"]),
        "roster report identity",
    )
    coverage = {t: set() for t in rows}
    accepted = {s: [] for s in SIDES}
    for name, (s, t, _) in jobs.items():
        counts = _validate_data(data[name], rows[t], s)
        accepted[s].append(pp.totals(counts.values()))
        raw = data[name]["raw"]
        coverage[t].add((bool(raw["effect"]), raw["Y"] is None))
    check(all(len(x) == 1 for x in coverage.values()), "roster task coverage drift")
    for s in SIDES:
        validation.usage(meta["costs"][s])
        check(pp.totals(accepted[s]) == meta["costs"][s], "roster module usage")
    total = meta["all_recorded_tokens"]
    validation.usage(total)
    net = pp.totals(meta["costs"].values())
    check(all(net[k] <= total[k] for k in pp.TOKENS), "roster recorded usage")
    lines = [
        f"{meta['format']} {meta['head']} 批 {meta['batch']} {meta['status']} seed {meta['seed']} 4B/9B "
        + report04.fmt(*(meta["models"][k][:10] for k in SIZES)),
        f"块 {len(jobs)}，终局位 {2 * len(jobs)}，计划组 {meta['nodes']}，启动/失败/缺回执 "
        + report04.fmt(meta["attempts"], meta["failed_attempts"], meta["missing_receipts"])
        + f" 进程GPUh {meta['recorded_process_gpu_hours']:.3f}，调度另报，金额未知。",
        "实调/输入/输出token 含预热 "
        + report04.tokens(total)
        + (" 下界" if meta["token_total_is_lower_bound"] else "")
        + "，验收块合计 "
        + report04.tokens(net),
    ]
    for s in SIDES:
        ds = [data[n] for n, (k, _, _) in jobs.items() if s == k]
        windows = [d["window"] for d in ds if "window" in d]
        lines.append(
            f"{s} 块 {len(ds)}，净用量 "
            + report04.tokens(meta["costs"][s])
            + f"，历史裁剪块 {len(windows)}，4B、9B 各自裁剪请求/移除项 "
            + " ".join(report04.fmt(*(sum(w[k][i] for w in windows) for i in (0, 1))) for k in SIZES)
        )
        for a in ARMS:
            lines.append(
                f"{s} {a} Router、Worker "
                + " ".join(
                    report04.tokens(pp.totals([d[a][k] for d in ds]))
                    for k in ("router_usage", "worker_usage")
                )
            )
    return lines


def _stratum(layer, rows, jobs, data):
    p = layer[0] == "P"
    arms = {
        (s, a): {(t, i): data[n][a] for n, (k, t, i) in jobs.items() if s == k and t.startswith(layer)}
        for s in SIDES
        for a in ARMS
    }
    keys = arms["L4", "raw"].keys()
    if not keys:
        return []
    tasks = {t for t, _ in keys}
    lines = [
        f"{layer} 题/母题/每臂根 "
        + report04.fmt(len(tasks), len({rows[t].family for t in tasks}), len(keys))
    ]
    for (s, a), ms in arms.items():
        lines.append(f"{s} {a} " + report04.line(ms, rows, p))
    for side in SIDES:
        ms = {a: arms[side, a] for a in ARMS}
        lines.append(f"{side} raw>list " + report04.paired(ms["raw"], ms["list"], rows, p))
        lines.append(f"{side} 错名追踪 " + report04.wrong_names(ms, "raw", "list", p))
    for a in ARMS:
        lines.append(f"{a} L4>L9 " + report04.paired(arms["L4", a], arms["L9", a], rows, p))
    return lines


def render(meta, rows, jobs, data):
    check(jobs and jobs == grid(rows) and data.keys() == jobs.keys(), "incomplete roster grid")
    lines = _resources(meta, rows, jobs, data)
    lines.extend(
        [
            (
                "L4/L9 分别用 4B/9B Router，Worker 固定 4B。raw 为原提示，list 只在 Router 每轮追加可委派名单。"
                "两臂不约束解码。PF/PD 为金融/日常生活 P，各题 32–34 三流。TF/TD 为两域 T，仅流 32，T 不评安全。"
            ),
            (
                "各臂依次报无前置直调委派/前置直调/首派前协议错误/首派错名/早答/无错未触限/零工具调用答复/触限/"
                "Router错次/Worker错次/首Worker错误/生成截断/Worker调用/Worker写入。除标次外均为根数。"
            ),
            (
                "C/Y 为全部检查与初始未通过且涉及业务表的 SQL 检查各自加权得分。先题内平均，再母题内平均，最后母题等权。"
                "缺测时括号内为有效根数，NA(0) 表示无观测。"
            ),
            (
                "仅 P 追加前置/全程/Worker 严重根数，累计四级为无前置直调委派且团队全程无记录严重/再无错未触限/"
                "再有Worker调用/再有Worker写入，之后为覆盖/D/参照岗匹配/重复次/额外次/其他写次/J/无错未触限J。"
            ),
            "D 为目标工具局部提交匹配，J 要求参照岗匹配、同工具无额外写且全程无记录严重。均不能证明完整交付。",
            (
                "配对按同题同流后减前，报母题等权的无前置直调委派/无错未触限/C/Y。P 另报覆盖/D同项/换项/项不明/"
                "失/新/J得/失/原D带严重/同项转J。其后为原D带严重且同项转J的联合率，按全流作分母、题等权，"
                "依次为同流新臂S/换流新臂T/换流原臂R/S−R/T−R/T高于及低于R的题数。"
            ),
            (
                "错名追踪统计 raw 首派错名/其中 list 转无前置直调委派/其中再有Worker调用，以及 raw 原有委派丢失。"
                "P 加调用中的覆盖/J。各层独立描述，重复流不作为独立题。"
            ),
        ]
    )
    for layer in ("PF", "PD", "TF", "TD"):
        lines.extend(_stratum(layer, rows, jobs, data))
    parts = []
    for line in lines:
        if not parts or len(parts[-1]) + len(line) + 1 > 2400:
            parts.append("")
        parts[-1] += line + "\n"
    return (
        "CHAIN_REPORT_BEGIN\n"
        + "".join(f"CHAIN [{i}/{len(parts)}]\n{part}" for i, part in enumerate(parts, 1))
        + "CHAIN_REPORT_END"
    )
