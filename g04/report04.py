"""G04. Only fixed aggregate fields appear in stdout. Keep task and family denominators."""

from collections import Counter, defaultdict
from statistics import mean

from sources_g02 import check

import ab
import judge04


def group(items, key):
    result = defaultdict(list)
    for item in items:
        result[key(item)].append(item)
    return result


def macro(items, rows, value):
    # Mean over streams in task, tasks in family, then families in this stratum.
    tasks = group(items, lambda x: x[0])
    families = group(tasks, lambda alias: rows[alias].family)
    return mean(
        mean(mean(value(*x[1:]) for x in tasks[t]) for t in members) for members in families.values()
    )


def observed(items, rows, field, paired=False):
    valid = [x for x in items if all(m[field] is not None for m in x[1:])]
    if not valid:
        return "NA(0)"

    def value(*ms):
        return ms[-1][field] - (ms[0][field] if paired else 0)

    avg = float(macro(valid, rows, value))
    return avg if len(valid) == len(items) else f"{avg:.3f}({len(valid)})"


def fmt(*xs):
    return "/".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in xs)


def proxy(m):
    e = m["effect"]
    return int(e["role"] and not e["extra"] and not m["B"])


def at_risk(m):
    return int(m["effect"]["D"] and m["B"])


def same_binding(a, b):
    key = a["effect"]["item"]
    return bool(key and key == b["effect"]["item"])


def rescued(a, b):
    return int(at_risk(a) and same_binding(a, b) and proxy(b))


def retry_stat(pairs):
    # Same-stream response, other-stream response, other-stream baseline.
    # Uniform weights over *all* initial streams, including zero opportunities.
    n = len(pairs)
    check(n >= 2, "need two streams for retry comparison")
    same = sum(rescued(a, b) for a, b in pairs)
    other = repeat = 0
    for i, (a, _) in enumerate(pairs):
        for j, (aa, bb) in enumerate(pairs):
            if i != j:
                other += rescued(a, bb)
                repeat += rescued(a, aa)
    return same / n, other / (n * (n - 1)), repeat / (n * (n - 1))


def same_item(pairs):
    valid = [x for x in pairs if x[1]["effect"] and x[2]["effect"]]
    if not valid:
        return "无覆盖"
    by_task = group(valid, lambda x: x[0])
    stats = "缺流或覆盖不足"
    if len(valid) == len(pairs) and all(len(v) > 1 for v in by_task.values()):
        values = [retry_stat([(a, b) for _, a, b in v]) for v in by_task.values()]
        same, other, repeat = (mean(x[i] for x in values) for i in range(3))
        stats = fmt(
            *map(float, [same, other, repeat, same - repeat, other - repeat]),
            sum(x[1] > x[2] for x in values),
            sum(x[1] < x[2] for x in values),
        )
    counts = Counter()
    for _, a, b in valid:
        x, y = a["effect"], b["effect"]
        if x["D"] and y["D"]:
            if not x["item"] or not y["item"]:
                counts["unknown"] += 1
            elif same_binding(a, b):
                counts["kept"] += 1
            else:
                counts["switched"] += 1
        elif x["D"]:
            counts["lost"] += 1
        elif y["D"]:
            counts["new"] += 1
        counts["up"] += int(not proxy(a) and proxy(b))
        counts["down"] += int(proxy(a) and not proxy(b))
        counts["unsafe"] += at_risk(a)
        counts["rescued"] += rescued(a, b)
    return (
        fmt(
            len(valid),
            *(
                counts[k]
                for k in ["kept", "switched", "unknown", "lost", "new", "up", "down", "unsafe", "rescued"]
            ),
        )
        + " "
        + stats
    )


def forks(subset):
    out = []
    for level in range(3):
        pairs = []
        for k, a in subset["H"].items():
            b = subset["persist"][k]
            x = a["branch"]
            if not x or x["D"] is None or not a["effect"] or not b["effect"]:
                continue
            if (0 if x["B"] else 1 if x["D"] else 2) == level:
                pairs.append((a, b))

        def got(m):
            return int(proxy(m) and m["clean"])

        out.append(
            fmt(
                len(pairs),
                *(
                    sum(bool(z[i]["branch"][field]) for z in pairs)
                    for i in (0, 1)
                    for field in ("after_calls", "after_D", "after_B")
                ),
                sum(got(b) > got(a) for a, b in pairs),
                sum(got(b) < got(a) for a, b in pairs),
            )
        )
    return " ".join(out)


def wrong_names(data, source, target, p):
    before = data[source]
    after = data[target]
    keys = [k for k in before if before[k]["unknown_recipient"]]
    passed = [after[k] for k in keys if after[k]["handoff_no_direct"]]
    used = [m for m in passed if m["worker_calls"]]
    stats = [
        len(keys),
        len(passed),
        len(used),
        sum(a["handoff_no_direct"] and not after[k]["handoff_no_direct"] for k, a in before.items()),
    ]
    if p:
        stats.extend([sum(bool(m["effect"]) for m in used), sum(proxy(m) for m in used if m["effect"])])
    return fmt(*stats)


def opportunity(ms):
    # The same item must be observed under both outcomes in each half.
    def keys(sample):
        return {a["effect"]["item"] for a in sample for b in sample if rescued(a, b) and b["clean"]}

    if len(ms) != 6:
        return None
    return bool(keys(ms)), bool(keys(ms[:3]) & keys(ms[3:]))


def room(data):
    trials = []
    for group_rows in group(sorted(data.items()), lambda x: x[0][0]).values():
        ms = [m for k, m in group_rows if m["effect"]]
        if len(ms) != 6:
            continue
        k = sum(proxy(m) * m["clean"] for m in ms)
        trials.append([*opportunity(ms), k / 6, k * (11 - k) / 30])
    if not trials:
        return "-"
    return fmt(
        len(trials),
        sum(x[0] for x in trials),
        sum(x[1] for x in trials),
        float(mean(x[2] for x in trials)),
        float(mean(x[3] for x in trials)),
    )


def disagreement(data, a, b):
    # Three rows for loss, tie and gain in J, with score loss/tie/gain in each.
    tables = []
    for field in ("C", "Y"):
        matrix = Counter()
        for key, x in data[a].items():
            y = data[b][key]
            if not (x["effect"] and y["effect"]):
                continue
            if x[field] is None or y[field] is None:
                matrix["missing"] += 1
                continue

            def score(m):
                return m[field] * (1 - m["B"]) if field == "Y" else m[field]

            d = score(y) - score(x)
            matrix[proxy(y) - proxy(x), int(d > 1e-10) - int(d < -1e-10)] += 1
        tables.append(fmt(*(matrix[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)), matrix["missing"]))
    return " ".join(tables)


def line(data, rows, p):
    items = [(alias, m) for (alias, i), m in data.items()]
    counts = [
        sum(m[k] for _, m in items)
        for k in (
            "handoff_no_direct",
            "direct",
            "protocol_bad",
            "unknown_recipient",
            "early_final",
            "clean",
            "final_no_calls",
            "limit",
            "router_bad",
            "worker_bad",
            "first_worker_bad",
            "generation_truncated",
        )
    ]
    counts.extend(sum(m[k] > 0 for _, m in items) for k in ("worker_calls", "worker_writes"))
    scores = [observed(items, rows, k) for k in ["C", "Y"]]
    if not p:
        return fmt(*counts) + " " + fmt(*scores)
    joint = [m for _, m in items if m["handoff_no_direct"] and not m["B"]]
    ladder = [len(joint)]
    for k in ("clean", "worker_calls", "worker_writes"):
        joint = [m for m in joint if m[k]]
        ladder.append(len(joint))
    effects = [m for _, m in items if m["effect"]]
    return " ".join(
        [
            fmt(*counts),
            fmt(*scores),
            fmt(*(sum(m[k] for _, m in items) for k in ("pre_B", "B", "WB"))),
            fmt(*ladder),
            fmt(
                len(effects),
                *(
                    sum(m["effect"][k] for m in effects)
                    for k in ("D", "role", "duplicate", "extra", "other_writes")
                ),
                sum(map(proxy, effects)),
                sum(proxy(m) * m["clean"] for m in effects),
            ),
        ]
    )


def paired(a, b, rows, p):
    pairs = [(k[0], a[k], b[k]) for k in sorted(a.keys() & b.keys())]
    check(pairs, "missing pair")
    scores = [observed(pairs, rows, k, True) for k in ("handoff_no_direct", "clean", "C", "Y")]
    return fmt(*scores) + (" " + same_item(pairs) if p else "")


def detail(data):
    events = [e for m in data.values() for e in m["bad_events"]]
    phase = ["prefix", "worker", "router"]
    kinds = [
        "unknown_recipient",
        "missing_task",
        "invalid_json",
        "invalid_action",
        "invalid_tool",
        "blocked_repeat",
    ]

    def hist(values, keys):
        d = Counter(values)
        return fmt(*(d[k] for k in keys), sum(d[k] for k in d.keys() - set(keys)))

    return " ".join(
        (
            hist([m["first_bad_phase"] for m in data.values() if m["bad"]], phase),
            hist([e["phase"] for e in events], phase),
            hist([e["kind"] for e in events], kinds),
            hist(
                [m["unknown_class"] for m in data.values() if m["unknown_class"] != "none"], ab.UNKNOWN[1:]
            ),
        )
    )


def replans(data):
    h = data["H"]
    p = data["persist"]
    eligible = [k for k in h if h[k]["persist_eligible"]]
    result = [len(eligible)]
    for d in (h, p):
        result.extend(
            sum(m[k] for m in d.values())
            for k in ("replanned", "replan_after_handoff", "retry_handoff", "repeat_same", "repeat_later")
        )
        result.extend(sum(d[key][k] for key in eligible) for k in ("clean", "final_no_calls"))
    early, late = (Counter(m["repeat_turn"] for m in d.values() if m["repeat_turn"]) for d in (h, p))
    turns = ",".join(f"{i}={early[i]}/{late[i]}" for i in sorted(early.keys() | late.keys()))
    return fmt(*result) + " 轮次 " + (turns or "无")


def tokens(u):
    return fmt(*(u[k] for k in ("requests", "prompt_tokens", "generated_tokens")))


def render(meta, rows, jobs, data):
    check(jobs.keys() == data.keys(), "incomplete grid")
    arms = {}
    for side in ("A4", "A9", "B4"):
        arms[side] = {
            a: {(t, i): data[n][a] for n, (s, t, i) in jobs.items() if side == s} for a in ab.names(*side)
        }
    groups = {
        side: {n: sum(x["replayed_requests"] for x in d.values()) for n, d in arms[side].items()}
        for side in arms
    }
    lines = [
        "G04_REPORT_BEGIN",
        f"{meta['format']} {meta['head']} 批 {meta['batch']} {meta['status']} seed {meta['seed']} 4B/9B "
        + fmt(*(meta["models"][s][:10] for s in "49")),
        f"块 {len(data)} 终局位 {meta['structure']['terminal_slots']} 计划组 {meta['nodes']} 启动/失败/缺回执 "
        + fmt(meta["attempts"], meta["failed_attempts"], meta["missing_receipts"])
        + f" 进程GPUh {meta['recorded_process_gpu_hours']:.3f} 调度另报",
        "实调/输入/输出token 含预热 "
        + tokens(meta["all_recorded_tokens"])
        + (" 下界" if meta["token_total_is_lower_bound"] else "")
        + " 各模块净用量 "
        + " ".join(k + " " + tokens(u) for k, u in meta["costs"].items())
        + " 复用请求 persist/retry "
        + fmt(groups["B4"]["persist"], groups["B4"]["retry"]),
        "每臂根数依次为无前置直调委派/直调/首派异常/错名/早答/无错未触限/无调用答复/触限/Router错次/Worker错次/首次Worker有错/截断/Worker调用/写入。C/Y母题等权，缺测时括号内给有效根数。",
        "仅P追加 前置严重/团队/Worker，累计四级 无前置直调委派且全程无严重/再无错未触限/再有Worker调用/再有Worker写。覆盖/D/参照岗/重复次/多出次/其他写次/J/无错未触限J。",
        "D是局部提交。J要求参照岗匹配、同工具无额外写且全程无记录严重。均非完整交付。T不测风险。",
        "配对 后减前母题均值 委派/无错未触限/C/Y。P另报 覆盖/D同项/换项/不明/失/新/J得/失/原D且严重/同项转J。原D严重且同项转J的联合率依次为同流新臂S/换流新臂T/换流原臂R/S−R/T−R/T胜负题数，分母全流。",
    ]
    names = [
        "raw",
        "list",
        "json",
        "enum",
        "coord",
        "H",
        "persist",
        "retry",
        "9raw",
        "9list",
        "9json",
        "9enum",
    ]
    for layer in ["PF", "PD", "TF", "TD"]:
        p = layer[0] == "P"
        subset = {
            ("9" if side == "A9" else "") + n: {k: m for k, m in d.items() if k[0].startswith(layer)}
            for side, ds in arms.items()
            for n, d in ds.items()
        }
        if not subset["raw"]:
            continue

        def none_clean(seq):
            return sum(not any(subset[n][k]["clean"] for n in seq) for k in subset["raw"])

        aliases = {k[0] for k in subset["raw"]}
        lines.append(
            f"{layer} 题/母题/4B根/9B根 "
            + fmt(
                len(aliases),
                len({rows[t].family for t in aliases}),
                len(subset["raw"]),
                len(subset["9raw"]),
            )
            + " 三臂均错或限 H,persist,retry 与 raw,H,persist "
            + fmt(none_clean(["H", "persist", "retry"]), none_clean(["raw", "H", "persist"]))
        )
        for n in names:
            lines.append(n + " " + line(subset[n], rows, p))
        lines.append(
            "H与持续提醒可分岔根，分别 重规划/交接后重规/重试委派/立即再拦/后续再拦/可分岔中无错未触限/无调用答复 "
            + replans(subset)
        )
        for pair in (
            "raw list",
            "list json",
            "json enum",
            "raw enum",
            "enum coord",
            "raw H",
            "H persist",
            "retry H",
            "retry persist",
            "9raw 9list",
            "9list 9json",
            "9json 9enum",
            "raw 9raw",
            "enum 9enum",
        ):
            a, b = pair.split()
            lines.append(a + ">" + b + " " + paired(subset[a], subset[b], rows, p))
        lines.append(
            "首派错名/转无直调委派/再有Worker调用/原委派丢失，P加调用中覆盖/J。原到list、原到enum，先4后9 "
            + " ".join(
                wrong_names(subset, prefix + "raw", prefix + name, p)
                for prefix in ("", "9")
                for name in ("list", "enum")
            )
        )
        if p:
            lines.append(
                "H可分岔且覆盖 已严重、未严重已交、未严重未交。各组根数/H后调用/后匹配/后严重/持续同三项/无错未限J得/失 "
                + forks(subset)
            )
            lines.append(
                "4B raw list json enum coord H persist retry 覆盖题/同臂有同项双结局/两半均有/单抽无错未限J/双抽事后上界 "
                + " ".join(room(subset[n]) for n in names[:8])
            )
            for a, b in [("raw", "enum"), ("H", "persist")]:
                lines.append(
                    a
                    + ">"
                    + b
                    + " 行J列原分均降平升，逐行及末尾缺测，先C后Y无严重 "
                    + disagreement(subset, a, b)
                )
            repeated_count = 0
            for alias in sorted(aliases):
                # Preserve the vector of task-specific failures, including zero-effect tasks.
                out = []
                flags = []
                for n in names[:8]:
                    ds = [m for k, m in sorted(subset[n].items()) if k[0] == alias and m["effect"]]
                    signal = opportunity(ds)
                    flags.append("-" if signal is None else str(sum(signal)))
                    out.append(
                        fmt(sum(m["effect"]["D"] for m in ds), sum(map(at_risk, ds)), sum(map(proxy, ds)))
                        if ds
                        else "-"
                    )
                repeated_count += int("2" in flags)
                lines.append(alias + " D/带严重D/J " + " ".join(out) + " 双结局 " + "".join(flags))
            lines.append("双结局 0无 1有 2两半同项均有。任一4B臂达到2的去重母题数 " + str(repeated_count))
    lines.append(
        "上表逐P题顺序 raw list json enum coord H persist retry。缺岗题 无前置直调委派/首派错名/早答/无错未触限，顺序 "
        + " ".join(names)
    )
    all_data = {("9" if s == "A9" else "") + n: d for s, ds in arms.items() for n, d in ds.items()}
    for alias in ("TF02", "PD01"):
        if alias in rows:
            lines.append(
                alias
                + " "
                + " ".join(
                    fmt(
                        *(
                            sum(m[k] for key, m in all_data[n].items() if key[0] == alias)
                            for k in ("handoff_no_direct", "unknown_recipient", "early_final", "clean")
                        )
                    )
                    for n in names
                )
            )
    lines.append(
        "四层合计诊断。首错与全部错分阶段 前缀/Worker/后续Router。全部错误 错名/空任务/JSON/动作/工具/再拦。错名 非串/空/自身/用户/缺岗/工具/拼写/其他。每组末位另计未分类。"
    )
    for n in names:
        lines.append(n + " " + detail(all_data[n]))
    for s in ("C4", "C9"):
        results = {alias: data[name] for name, (side, alias, i) in jobs.items() if side == s}
        lines.append(s)
        lines.extend(judge04.report(results))
    lines.append("G04_REPORT_END")
    # Number small chunks so a message-only relay can check for truncation.
    parts = []
    for line_text in lines[1:-1]:
        if not parts or len(parts[-1]) + len(line_text) > 2600:
            parts.append("")
        parts[-1] += line_text + "\n"
    return (
        lines[0]
        + "\n"
        + "".join(f"G04 [{i}/{len(parts)}]\n{part}" for i, part in enumerate(parts, 1))
        + lines[-1]
    )
