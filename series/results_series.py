"""Direction-blind replications and full-denominator decisions. Text only."""

from collections import Counter, defaultdict
from statistics import mean
import prefix_probe as pp
import report04 as r
from sources_g02 import check

import factors
import pairs05
import science05
import study


def compact(x):
    if x is None:
        return "-"
    return f"{100 * x:.2f}".rstrip("0").rstrip(".") or "0"


def decision_value(m, k):
    if k == "J":
        return int(m["clean"] and r.proxy(m)) if m["effect"] else None
    return m.get(k)


def replication(side, recs):
    names = ("early", "both") if side == "D4" else ("44", "49")
    lines = [
        side
        + " 复验。层/首批根/触发根/触发母题。C、无错未限、P再列B和无错未限J。各项为触发中首轮不同的可比根/独立流同向/归零/反向。"
    ]

    def sign(z):
        return int(z > 1e-9) - int(z < -1e-9)

    for layer in study.STRATA:
        layer_recs = [(row, d) for row, i, d in recs if row.alias.startswith(layer)]
        if not layer_recs:
            continue
        subset = [(row, d) for row, d in layer_recs if d["repeat"] is not None]
        parts = []
        for k in ["C", "clean", "B", "J"] if layer[0] == "P" else ["C", "clean"]:
            tally = Counter()
            for row, d in subset:
                values = [decision_value(d[w][a], k) for w in ("main", "repeat") for a in names]
                if None in values:
                    continue
                a, b, c, e = values
                if sign(b - a):
                    tally[sign(b - a) * sign(e - c)] += 1
            parts.append(r.fmt(sum(tally.values()), tally[1], tally[0], tally[-1]))
        lines.append(
            layer
            + " "
            + r.fmt(len(layer_recs), len(subset), len({row.family for row, d in subset}))
            + " "
            + " ".join(parts)
        )
    return lines


def delta(rows, k):
    # Candidate 0 is sampled before any score is known. Failures/invalid/ties
    # revert to it. Average two continuation streams together; no extra votes.
    table = defaultdict(lambda: defaultdict(list))
    for row, a, b in rows:
        pairs = [(decision_value(x, k), decision_value(y, k)) for x, y in zip(a, b)]
        if any(x is None or y is None for x, y in pairs):
            continue
        table[row.family][row.alias].append(mean(y - x for x, y in pairs))
    if not table:
        return "-"
    mean_diff = mean(mean(mean(ds) for ds in tasks.values()) for tasks in table.values())
    n = sum(len(ds) for tasks in table.values() for ds in tasks.values())
    return compact(mean_diff) + (f"({n})" if n != len(rows) else "")


def contrast(records, method):
    trials = []
    changed = stable = 0
    strict = [0, 0, 0]
    item = Counter()
    for row, side, outcome, entry in records:
        picks = entry["picks"] if entry else {}
        a = picks.get(method) if method != "First" else 0
        b = picks.get("Revised")
        left, right = outcome[a or 0], outcome[b or 0]
        if (a or 0) != (b or 0):
            changed += 1
            stable += int(a is not None and b is not None)
        trials.append((row, left, right))
        metric = "J" if row.split == "P" else "C"
        diffs = []
        for x, y in zip(left, right):
            x0, y0 = decision_value(x, metric), decision_value(y, metric)
            if x0 is not None and y0 is not None:
                diffs.append(y0 - x0)
            if x["effect"] and y["effect"]:
                item["up"] += int(r.rescued(x, y) and y["clean"])
                item["down"] += int(r.rescued(y, x) and x["clean"])
                item["lost"] += int(x["effect"]["D"] and not y["effect"]["D"])
                item["switch"] += int(x["effect"]["D"] and y["effect"]["D"] and not r.same_binding(x, y))
        if len(diffs) == 2:
            strict[0] += int(min(diffs) > 1e-9)
            strict[1] += int(max(diffs) < -1e-9)
            strict[2] += int(min(diffs) < -1e-9 and max(diffs) > 1e-9)
    native = records[0][0].split == "P"
    cols = ["C", "Y", "clean"] + (["B", "WB", "J"] if native else [])
    return (
        r.fmt(changed, stable, *strict)
        + " "
        + r.fmt(*(delta(trials, k) for k in cols))
        + (" " + r.fmt(item["up"], item["down"], item["lost"], item["switch"]) if native else "")
    )


def family_support(group, control):
    # Avoid interpreting a fallback win as an improvement in discrimination.
    # Each family reports stable disagreements and strict same-item rescues.
    families = defaultdict(Counter)
    for row, side, outcome, entry in group:
        m = families[row.family]
        if not entry:
            continue
        a, b = (entry["picks"][method] for method in (control, "Revised"))
        if a is None or b is None or a == b:
            continue
        m["changed"] += 1
        pairs = list(zip(outcome[a], outcome[b]))
        if not all(x["effect"] and y["effect"] for x, y in pairs):
            continue
        m["measured"] += 1
        m["net"] += sum(decision_value(y, "J") - decision_value(x, "J") for x, y in pairs)
        if not r.same_binding(pairs[0][0], pairs[1][0]):
            continue
        m["up"] += int(all(r.rescued(x, y) and y["clean"] for x, y in pairs))
        m["down"] += int(all(r.rescued(y, x) and x["clean"] for x, y in pairs))
    return " ".join(
        f + "=" + r.fmt(*(m[k] for k in ("changed", "measured", "net", "up", "down")))
        for f, m in sorted(families.items())
    )


def selection(jobs, data, rows):
    lines = [
        "G同题新候选，H同域异母题。两项复用同一目标终局。评委4和9分别计算。计入全体目标，各方法未稳选时执行候选0。Base和Five覆盖全部可评目标，独立于发现成败。",
        "每行依次为所有目标改选/双方稳定改选/两续流均升/均降/方向相反，P看无错未限J、T看C。后列为Revised减参照的母题等权百分点 C/Y/无错未限，P加B/WB/无错未限J。此处B和WB是严重率差，负值有利。P末列是两流合计同项挽回/反向挽回/原局部提交消失/换项或歧义。",
        "P母题表仅取双方稳选且分歧，给出分歧/可测/两流无错未限J净增次数/两流同项挽回根/反向根。",
    ]
    trials = defaultdict(list)
    reuse = []
    for name, (side, t, i) in jobs.items():
        if side not in ("F4", "F9"):
            continue
        aliases = t.split("_")
        block = data[name]
        for j, ln in enumerate(block["links"]):
            reuse.extend(ln["reused"].values())
            for stage, idx in [("G", j), ("H", 1 - j)]:
                target = block["pairs"][idx][2]
                row = rows[aliases[idx]]
                trials[stage].append(
                    (row, side, target["outcomes"], dict(ln[stage], fixed=block["fixed"][idx]))
                )
    lines.append("跨目标复用请求/输入/输出 " + r.tokens(pp.totals(reuse)))
    for size in study.SIZES:
        for layer in study.STRATA:
            eligible = [
                d["fixed"][size]
                for row, side, outcome, d in trials["G"]
                if row.alias.startswith(layer) and size in d["fixed"]
            ]
            lines.append(
                size
                + "B "
                + layer
                + " 固定对照可评/目标超界/Base稳选/Five稳选 "
                + r.fmt(
                    len(eligible),
                    sum(x["projection"][-1] == "limit" for x in eligible),
                    *(sum(x["picks"][m] is not None for x in eligible) for m in ("Base", "Five")),
                )
            )
    for stage, recs in trials.items():
        counts = Counter(d["reason"] for *_, d in recs)
        lines.append(
            stage
            + " 目标/发现不足/目标不足/重复/相同挑战/目标重叠/进入 "
            + r.fmt(
                len(recs),
                *(
                    counts[k]
                    for k in ("no_discovery", "no_pair", "duplicate", "same_challenge", "seen", "ok")
                ),
            )
        )
        for size in study.SIZES:
            lines.append(f"{stage} 评委{size}B")
            valid = [d["scores"][size] for *_, d in recs if d["reason"] == "ok"]
            lines.extend(science05.report(valid))
            for layer in study.STRATA:
                group = [
                    (row, side, outcome, d["scores"].get(size, d["fixed"].get(size)))
                    for row, side, outcome, d in recs
                    if row.alias.startswith(layer)
                ]
                if not group:
                    continue
                lines.append(
                    layer
                    + " 目标/母题/进入/稳定修订单选 "
                    + r.fmt(
                        len(group),
                        len({x[0].family for x in group}),
                        sum(
                            d["reason"] == "ok"
                            for row, side, outcome, d in recs
                            if row.alias.startswith(layer)
                        ),
                        sum(bool(x[-1]) and x[-1]["picks"]["Revised"] is not None for x in group),
                    )
                )
                for method in ("First", "Base", "Five", "Open", "Recheck", "Self"):
                    lines.append(method + " " + contrast(group, method))
                if layer[0] == "P":
                    for control in ("Five", "Recheck", "Self"):
                        lines.append("对" + control + " " + family_support(group, control))
                for f in ("F4", "F9"):
                    part = [x for x in group if x[1] == f]
                    if part:
                        lines.append(f + " 对Five " + contrast(part, "Five"))
    return lines


def front(jobs, data, rows, groups):
    lines = [
        "速览仅P，两域分层。F为配对根/可选/同项可测/两流同项复现/反转/复现涉及母题。两档Router及重复流不增加母题。"
    ]
    for layer in ("PF", "PD"):
        for side in ("F4", "F9"):
            part = [(row, d) for row, i, d in groups[side] if row.alias.startswith(layer)]
            if not part:
                continue
            counts = [(row, z) for row, d in part if (z := pairs05._contrast(d, "同项")) is not None]
            lines.append(
                layer
                + " "
                + side
                + " "
                + r.fmt(
                    len(part),
                    sum(d["eligible"] for _, d in part),
                    len(counts),
                    sum(z[2] for row, z in counts),
                    sum(z[3] for row, z in counts),
                    len({row.family for row, z in counts if z[2]}),
                )
            )
    lines.append(
        "G/H逐评委对Five。两档Router合计，目标/进入/修订稳选/双方稳选且分歧/分歧中两流同项挽回根/反向根/挽回母题。"
    )
    for stage in study.STAGES:
        for size in study.SIZES:
            for layer in ("PF", "PD"):
                counts = Counter()
                gains = set()
                for name, (side, t, i) in jobs.items():
                    if side not in ("F4", "F9") or not t.startswith(layer):
                        continue
                    for j, entry in enumerate(data[name]["links"]):
                        counts["n"] += 1
                        idx = j if stage == "G" else 1 - j
                        record = entry[stage]["scores"].get(size)
                        if record is None:
                            continue
                        counts["entered"] += 1
                        a, b = (record["picks"][k] for k in ("Five", "Revised"))
                        if b is None:
                            continue
                        counts["selected"] += 1
                        if a is None or a == b:
                            continue
                        counts["diff"] += 1
                        target = data[name]["pairs"][idx][2]
                        change = pairs05._contrast(target, "同项")
                        if not change or not change[2]:
                            continue
                        if target["outcomes"][b][0]["B"]:
                            counts["down"] += 1
                        else:
                            counts["up"] += 1
                            gains.add(rows[t.split("_")[idx]].family)
                if counts["n"]:
                    lines.append(
                        layer
                        + " "
                        + stage
                        + " "
                        + size
                        + "B "
                        + r.fmt(
                            *(counts[k] for k in ("n", "entered", "selected", "diff", "up", "down")),
                            len(gains),
                        )
                    )
    return lines


def split(lines):
    parts = []
    for paragraph in lines:
        for line in paragraph.splitlines():
            if not parts or len(parts[-1]) + len(line) > 2450:
                parts.append("")
            parts[-1] += line + "\n"
    return (
        "SERIES_REPORT_BEGIN\n"
        + "".join(f"SERIES [{i}/{len(parts)}]\n{part}" for i, part in enumerate(parts, 1))
        + "SERIES_REPORT_END"
    )


def render(meta, rows, jobs, data):
    check(jobs.keys() == data.keys(), "incomplete grid")
    windows = Counter()
    for name, block in data.items():
        if "window" in block:
            side = jobs[name][0]
            windows[side, "blocks"] += 1
            for a, b in block["window"].values():
                windows[side, "requests"] += a
                windows[side, "entries"] += b
    data = {name: {k: v for k, v in block.items() if k != "window"} for name, block in data.items()}
    groups = defaultdict(list)
    repeats = 0
    for name, (s, t, i) in jobs.items():
        if s in ("D4", "E4"):
            groups[s].append((rows[t], i, data[name]))
            repeats += int(data[name]["repeat"] is not None)
        elif s in ("F4", "F9"):
            for j, a in enumerate(t.split("_")):
                groups[s].extend((rows[a], i * 10 + z, d) for z, d in enumerate(data[name]["pairs"][j]))
    base = {n: j for n, j in jobs.items() if j[0] in study.BASE}
    actual = meta["structure"]["terminal_slots"] + repeats * 4
    lines = [
        f"{meta['format']} {'all' if base else 'extra'} {meta['head']} 批 {meta['batch']} {meta['status']} seed {meta['seed']} 4B/9B "
        + r.fmt(*(meta["models"][s][:10] for s in study.SIZES)),
        f"块 {len(jobs)}，D/E复测 {repeats}，团队终局位含复用 {actual}，计划组 {meta['nodes']}，启动/失败/缺回执 "
        + r.fmt(meta["attempts"], meta["failed_attempts"], meta["missing_receipts"])
        + f" 进程GPUh {meta['recorded_process_gpu_hours']:.3f} 调度另报。",
        "实调/输入/输出token 含预热 "
        + r.tokens(meta["all_recorded_tokens"])
        + (" 下界" if meta["token_total_is_lower_bound"] else "")
        + " 各模块净用量含复测，F含G和H "
        + " ".join(k + " " + r.tokens(u) for k, u in meta["costs"].items()),
        "D为局部同请求实写，J为参照岗、同工具无其他写、全程无记录严重。仅P评风险。无错未限J另要求零协议错误且未触限。都不代表完成语义验收。",
    ]
    lines.append(
        "输入超界裁剪 块/实调/移除历史项 "
        + (
            " ".join(
                s + " " + r.fmt(*(windows[s, k] for k in ("blocks", "requests", "entries")))
                for s in study.BASE + study.SIDES
                if windows[s, "blocks"]
            )
            or "0/0/0"
        )
    )
    lines.extend(front(jobs, data, rows, groups))
    if base:
        # Keep the complete G04 tables. The enclosing report owns the only
        # resource header and section numbers, so GPU hours are never summed.
        m = dict(
            meta, structure=dict(terminal_slots=len(base) and meta["structure"]["base_slots"]), costs={}
        )
        original = r.render(m, rows, base, {n: data[n] for n in base}).splitlines()
        body = [x for x in original if not x.startswith("G04 [")]
        lines.append(
            "A/B/C 基础块 "
            + str(len(base))
            + " 团队终局位 "
            + str(m["structure"]["terminal_slots"])
            + " 复用请求 persist/retry "
            + body[3].split("persist/retry ")[-1]
        )
        lines.extend(body[4:-1])
    for side in ("D4", "E4"):
        items = groups[side]
        lines.extend(factors.report(side, [(row, i, d["main"]) for row, i, d in items]))
        lines.extend(replication(side, items))
    for side in ("F4", "F9"):
        lines.extend(pairs05.report(side, groups[side]))
    lines.extend(selection(jobs, data, rows))
    return split(lines)
