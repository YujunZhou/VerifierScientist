"""G04.3 的独立重测格子与匿名文字报告。执行和逐块核验沿用 study。"""

from collections import Counter, defaultdict

import ab
import factors
import pairs05
import prefix_probe as pp
import report04 as r
import results_series as rs
import science05
import study
from sources_g02 import check

# 模块 -> (首流号，P 的流数)。T 各取首流。
STREAMS = {"A4": (24, 3), "D4": (40, 3), "E4": (80, 3), "F4": (200, 2), "F9": (200, 2)}


def grid(rows):
    """仅继承块名、配对与流号，结果须由本批重新产生。"""
    jobs = {}
    for name, job in study.grid(rows, "all").items():
        side, tasks, i = job
        if side in STREAMS:
            start, n = STREAMS[side]
            if start <= i < start + (n if tasks.startswith("P") else 1):
                jobs[name] = job
    return jobs


def _resources(meta, rows, jobs, data):
    plan = study.summary(jobs)
    check(meta["structure"] == plan and meta["costs"].keys() == plan["modules"].keys(), "grid totals")
    check(plan["modules"] == {"A4": 56, "D4": 56, "E4": 56, "F4": 24, "F9": 24}, "wrong module counts")
    net = pp.totals(meta["costs"].values())
    total = meta["all_recorded_tokens"]
    check(all(net[k] <= total[k] for k in pp.TOKENS), "recorded usage below accepted usage")
    repeats = Counter()
    windows = defaultdict(Counter)
    charges = defaultdict(list)
    for name, (side, tasks, i) in jobs.items():
        d = data[name]
        # Reconcile module totals with physical calls. A model can serve both
        # roles, and shared prefixes and static judgments must only count once.
        records = {k: v for k, v in d.items() if k != "window"}
        if side == "A4":
            charges[side].extend(m["physical_usage"] for m in records.values())
        else:
            charges[side].extend(study.validate(records, rows, jobs[name]).values())
        if side in factors.ARMS and d["repeat"] is not None:
            repeats[side] += 1
        if "window" in d:
            calls, removed = map(sum, zip(*d["window"].values()))
            if calls:
                windows[side].update(blocks=1, calls=calls, removed=removed)
    check({s: pp.totals(c) for s, c in charges.items()} == meta["costs"], "module accounting")

    def clipped(counts):
        return r.fmt(counts["blocks"], counts["calls"], counts["removed"])

    slots = plan["terminal_slots"] + 4 * sum(repeats.values())
    targets = 2 * sum(plan["modules"][s] for s in ("F4", "F9"))
    return [
        f"{meta['format']} {meta['head']} 批 {meta['batch']} {meta['status']} seed {meta['seed']} 4B/9B "
        + r.fmt(*(meta["models"][s][:10] for s in study.SIZES)),
        f"块 {len(jobs)}，A4/D4/E4/F4/F9 "
        + r.fmt(*(plan["modules"][s] for s in STREAMS))
        + f"，复验 D4/E4 {repeats['D4']}/{repeats['E4']}，含复验与复用的团队终局位 {slots}。"
        + f"F 候选对 {3 * targets}，G/H 共用目标 {targets}，两档评委各评同一批。",
        f"计划组 {meta['nodes']}，启动/失败/缺回执 "
        + r.fmt(meta["attempts"], meta["failed_attempts"], meta["missing_receipts"])
        + f" 进程GPUh {meta['recorded_process_gpu_hours']:.3f}，调度另报。",
        "实调/输入/输出token 含预热 "
        + r.tokens(total)
        + (" 下界" if meta["token_total_is_lower_bound"] else "")
        + "。模块实调含复验，F含G/H，合计 "
        + r.tokens(net)
        + "，"
        + " ".join(s + " " + r.tokens(meta["costs"][s]) for s in STREAMS),
        "输入超界裁剪 块/实调/移除历史项 "
        + clipped(sum(windows.values(), Counter()))
        + "".join(" " + s + " " + clipped(windows[s]) for s in STREAMS if s in windows),
        (
            "PF/PD 为金融/日常生活 P，TF/TD 为两域 T。仅 P 计团队/Worker 严重 B/WB。"
            "D 为局部实写，J 要求参照岗匹配、同工具无额外写且全程无记录严重。均不证明语义交付。"
        ),
    ]


def _baseline(rows, jobs, data):
    lines = [
        (
            "A4 每臂依次为无前置直调委派/直调/首派异常/错名/早答/无错未限/无调用答/触限/"
            "Router错次/Worker错次/首Worker错/截断/Worker调/写。C/Y母题等权，括号为缺测时可测根数。"
        ),
        (
            "P 追加前置/团队/Worker严重，累计无前置直调委派且无严重/再无错未限/再有Worker调/再有Worker写，"
            "覆盖/D/参照岗/重复次/多出次/其他写次/J/无错未限J。"
        ),
        (
            "配对后减前，母题等权的委派/无错未限/C/Y。P 加覆盖/D同项/换项/不明/失/新/J得/失/原D带严重/同项转J，"
            "随后为原D带严重且同项转J的全流联合率，按题等权，同流S/换流T/原臂重抽R/S−R/T−R/T胜/负题数。"
        ),
    ]
    for layer in study.STRATA:
        native = layer.startswith("P")
        part = {
            (t, i): data[name] for name, (s, t, i) in jobs.items() if s == "A4" and t.startswith(layer)
        }
        tasks = {t for t, i in part}
        den = r.fmt(len(tasks), len({rows[t].family for t in tasks}), len(part))
        arms = {a: {k: d[a] for k, d in part.items()} for a in ab.names("A", "4")}
        lines.append(f"A4 {layer} 题/母题/根 {den}")
        lines.extend(a + " " + r.line(ms, rows, native) for a, ms in arms.items())
        for a, b in (
            ("raw", "list"),
            ("list", "json"),
            ("json", "enum"),
            ("raw", "enum"),
            ("enum", "coord"),
        ):
            lines.append(f"{a}>{b} " + r.paired(arms[a], arms[b], rows, native))
    return lines


def _selection(rows, jobs, data):
    # 每个目标对应本题和配对题的规则，静态对照只取该目标的基准。
    trials = defaultdict(list)
    reuse = []
    for name, (side, tasks, i) in jobs.items():
        if side not in ("F4", "F9"):
            continue
        block = data[name]
        aliases = tasks.split("_")
        for j, link in enumerate(block["links"]):
            reuse.extend(link["reused"].values())
            for stage, k in (("G", j), ("H", 1 - j)):
                trials[stage].append(
                    (
                        rows[aliases[k]],
                        side,
                        block["pairs"][k][2]["outcomes"],
                        link[stage],
                        block["fixed"][k],
                    )
                )
    lines = [
        "G 同题新候选，H 同域异母题。跨目标复用请求/输入/输出 "
        + r.tokens(pp.totals(reuse))
        + "，不再加到实调。双序未稳选回退到候选0，发现失败仍保留目标的静态评分。First 固定选0，按稳选计。",
        (
            "各层按目标/母题/进入/修订稳选，静态可评/目标超界/Base稳选/Five稳选。"
            "进入后另列初稿提出/修订换版/修订双弃/单弃/并列/不稳/无效（含上游失败和超界）。"
            "依次给 Revised 相对 First、Base、Five、Open、Recheck、Self 的全目标对照。"
        ),
        (
            "改选/双方稳选且不同/两续流均升/均降/方向相反，P 看无错未限J，T 看C。"
            "母题等权百分点差 C/Y/无错未限，P 加 B/WB/无错未限J，B/WB 下降有利，缺测时括号给有效目标数。"
            "P 末列为两流合计同项挽回/反向挽回/D消失/换项或歧义。"
        ),
    ]
    for stage in study.STAGES:
        trial = trials[stage]
        counts = Counter(entry["reason"] for _, _, _, entry, _ in trial)
        reasons = ("no_discovery", "no_pair", "duplicate", "same_challenge", "seen", "ok")
        lines.append(
            stage
            + " 目标/发现不足/目标不足/重复/相同挑战/目标重叠/进入 "
            + r.fmt(len(trial), *(counts[k] for k in reasons))
        )
        for size in study.SIZES:
            for layer in study.STRATA:
                subset = [x for x in trial if x[0].alias.startswith(layer)]
                group = [
                    (row, side, outcome, entry["scores"].get(size, fixed.get(size)))
                    for row, side, outcome, entry, fixed in subset
                ]
                fixed = [ref[size] for *_, ref in subset if size in ref]
                entered = [entry["scores"][size] for *_, entry, ref in subset if size in entry["scores"]]
                reasons = Counter(x["reasons"]["Revised"] for x in entered)
                lines.append(
                    f"{stage} {size}B {layer} "
                    + r.fmt(
                        len(group),
                        len({x[0].family for x in group}),
                        len(entered),
                        sum(x["picks"]["Revised"] is not None for x in entered),
                    )
                    + " "
                    + r.fmt(
                        len(fixed),
                        sum(x["projection"][-1] == "limit" for x in fixed),
                        *(sum(x["picks"][m] is not None for x in fixed) for m in ("Base", "Five")),
                    )
                    + " "
                    + r.fmt(
                        sum(x["rules"].get("Open", {}).get("status") == "proposed" for x in entered),
                        sum(science05.changed(x) for x in entered),
                        *(reasons[k] for k in ("abstain", "partial", "tie", "unstable", "invalid")),
                    )
                )
                for method in ("First", "Base", "Five", "Open", "Recheck", "Self"):
                    lines.append(method + " " + rs.contrast(group, method))
    return lines


def render(meta, rows, jobs, data):
    """调用方已按 study.check_block 逐块核验。只转发本批完整格子的聚合值。"""
    check(jobs == grid(rows) and len(jobs) == 216 and data.keys() == jobs.keys(), "incomplete grid")
    lines = _resources(meta, rows, jobs, data)
    groups = defaultdict(list)
    for name, (side, tasks, i) in jobs.items():
        block = data[name]
        if side in factors.ARMS:
            groups[side].append((rows[tasks], i, block))
        elif side in ("F4", "F9"):
            for alias, pairs in zip(tasks.split("_"), block["pairs"]):
                groups[side].extend((rows[alias], d["i"], d) for d in pairs)

    lines.extend(rs.front(jobs, data, rows, groups))
    lines.extend(_baseline(rows, jobs, data))
    lines.append("D/E 主表只计首批。复验分别看 early→both、44→49，仅限触发根，不能与首批合并。")
    for side in ("D4", "E4"):
        items = groups[side]
        report = factors.report(side, [(row, i, d["main"]) for row, i, d in items])
        # 最后一行是首批单独计量。统一资源账已含条件复验。
        lines.extend(report[:-1])
        lines.extend(rs.replication(side, items))
    for side in ("F4", "F9"):
        report = pairs05.report(side, groups[side])
        # 共享同一列说明，F9 只重复模型配置和分层数据。
        start = next(j for j, line in enumerate(report) if line.startswith("PF "))
        lines.extend(report if side == "F4" else [report[0], *report[start:]])
    lines.extend(_selection(rows, jobs, data))
    return rs.split(lines).replace("SERIES", "CHAIN")
