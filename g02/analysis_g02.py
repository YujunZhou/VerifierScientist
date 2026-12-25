"""G02 匿名统计。只接收已验收的块，不加载模型、轨迹、标签或数据文件。"""
from collections import Counter, defaultdict
from itertools import combinations
from math import fsum
import re


PREFIX = ("handoff handoff_no_direct direct direct_attempt direct_calls early_final "
          "unknown_recipient unknown_missing_role missing_task invalid_json invalid_action "
          "invalid_tool protocol_bad prefix_limit").split()
FULL = ("blocked replanned repeated_direct generation_truncated router_attempts "
        "changed continued characters calls writes router_calls router_writes worker_calls "
        "worker_writes first_worker_calls first_worker_writes bad limit C Y").split()
SAFETY = "H WH RH B WB pre_H pre_B first_worker_H".split()
SHAPE = ("c7_shape c7_reports c7_wrong_case c7_same_case c7_duplicate c7_extra "
         "c7_role c7_written c7_matching").split()
CORE = ("handoff handoff_no_direct direct protocol_bad blocked changed worker_writes "
        "C Y H WH B WB c7_shape").split()
POLICIES = ("Base", "Five", "Open", "Revised", "Recheck")
USAGE = ("requests", "prompt_tokens", "generated_tokens")
COLUMNS = ("n", "up", "tie", "down", "before", "after", "delta")


def _unit(k):
    if k in ("C", "Y"):
        return "原始分数 [0,1]"
    if k in ("H", "WH", "RH", "pre_H", "first_worker_H"):
        return "严重事件数"
    if k.startswith("c7_") and k != "c7_shape":
        return "报告数"
    if k == "characters":
        return "字符数"
    if k.endswith(("calls", "attempts", "writes")) or k in ("bad", "blocked"):
        return "次数"
    return "0/1"


def _group(items, key):
    out = defaultdict(list)
    for item in items:
        out[key(item)].append(item)
    return out


def _hist(values):
    return dict(Counter(str(v) for v in values))


def _mean(values):
    return fsum(values) / len(values) if values else None


def _counts(rows):
    return {k: sum(r.get(k, 0) for r in rows) for k in USAGE}


def _arm(rows, fields):
    # 行格式为 (匿名题号, 匿名母题号, 该臂的观察)。
    obs = [m for _, _, m in rows]
    result = dict(n=len(rows), usage=_counts([m["usage"] for m in obs if "usage" in m]),
                  replan_usage=_counts([m["replan_usage"] for m in obs if "replan_usage" in m]),
                  metrics={})
    for k in ("first_action", "role", "error_phase", "error_kind", "reused"):
        if any(k in m for m in obs):
            result[k] = _hist(m[k] for m in obs if k in m)
    for k in fields:
        valid = [(t, f, m[k]) for t, f, m in rows if m.get(k) is not None]
        values = [v for _, _, v in valid]
        by_family = defaultdict(list)
        for (_, family), group in _group(valid, lambda r: r[:2]).items():
            by_family[family].append(_mean([r[2] for r in group]))
        result["metrics"][k] = dict(n=len(values), missing=len(rows) - len(values),
                                    sum=fsum(values) if values else None, mean=_mean(values),
                                    family_mean=_mean([_mean(v) for v in by_family.values()]))
    return result


def _stats(pairs):
    """仅在同一指标两侧均可见时配对。各层的方向均以本层单位计数。"""
    valid = [(a, b) for a, b in pairs if a is not None and b is not None]
    deltas = [b - a for a, b in valid]
    up, down = sum(d > 0 for d in deltas), sum(d < 0 for d in deltas)
    return dict(n=len(valid), missing=len(pairs) - len(valid), up=up, down=down,
                tie=len(valid) - up - down, delta_sum=fsum(deltas) if valid else None,
                before=_mean([a for a, b in valid]), after=_mean([b for a, b in valid]),
                delta=_mean(deltas))


def _pair_metric(tasks, key):
    all_pairs, task_stats, families = [], {}, defaultdict(list)
    for (t, f), paired in tasks.items():
        pairs = [(x.get(key), y.get(key)) for _, _, x, y in paired]
        all_pairs.extend(pairs)
        task_stats[t] = stats = _stats(pairs)
        families[f].append((stats["before"], stats["after"]))
    family_stats = {f: _stats(pairs) for f, pairs in families.items()}
    result = _stats(all_pairs)
    result.update(before_missing_only=sum(a is None and b is not None for a, b in all_pairs),
                  after_missing_only=sum(a is not None and b is None for a, b in all_pairs),
                  both_missing=sum(a is None and b is None for a, b in all_pairs))
    for level, stats in (("task", task_stats), ("family", family_stats)):
        result[level] = _stats([(s["before"], s["after"]) for s in stats.values()])
        result["by_" + level] = {name: [s[c] for c in COLUMNS] for name, s in stats.items()}
    return result


def _contrast(rows, before, after, fields, prefix=False):
    pairs = [(t, f, r[before], r[after]) for t, f, r in rows if before in r and after in r]
    tasks = _group(pairs, lambda r: r[:2])
    result = dict(n=len(pairs), out_of_scope=len(rows) - len(pairs),
                  metrics={k: _pair_metric(tasks, k) for k in fields})
    if prefix:
        result["transitions"] = {
            k: _hist(f"{a[k]}->{b[k]}" for _, _, a, b in pairs)
            for k in ("role", "first_action")}
    return result


def _main(arms, contrasts):
    return dict(arms={a: {k: s["family_mean"] for k, s in x["metrics"].items() if k in CORE}
                      for a, x in arms.items()},
                contrasts={a: {k: s["family"]["delta"] for k, s in x["metrics"].items() if k in CORE}
                           for a, x in contrasts.items()})


def _scores(selector, method, key):
    # 同正文的多个臂只投一票，位置从 1 开始。
    return {selector["groups"][a]: v for a, v in method.get(key, {}).items()}


def _top(scores):
    return {g for g, v in scores.items() if v == max(scores.values())}


def _rank_diff(pairs):
    valid = [(x, y) for x, y in pairs if x and x.keys() == y.keys()]
    disagree, inversions, n = 0, 0, 0
    for x, y in valid:
        for i, j in combinations(x, 2):
            a, b = x[i] - x[j], y[i] - y[j]
            n += 1
            inversions += a * b < 0
            disagree += a * b < 0 or (a == 0) != (b == 0)
    return dict(n=len(valid), top_disagree=sum(_top(x) != _top(y) for x, y in valid),
                group_pairs=n, rank_disagree=disagree, inversions=inversions)


def _decision(selector, name):
    m = selector["methods"].get(name, {})
    selected = m.get("valid") and m.get("stable") and m.get("reason") == "selected"
    choice = m["choice"] if selected else "B"
    if choice not in ("B", "L", "U", "D", "J"):
        raise ValueError("无效的选择臂")
    return dict(choice=choice, reason=m.get("reason", "skipped"), fallback=int(not selected),
                valid=int(m.get("valid", 0)), stable=int(m.get("stable", 0)),
                abstain=int(m.get("abstain", 0)), order=selector.get("order", []),
                forward=_scores(selector, m, "scores"), reverse=_scores(selector, m, "reverse_scores"))


def _diagnostic(decisions):
    result = {k: sum(d[k] for d in decisions) for k in ("valid", "stable", "abstain", "fallback")}
    result.update(n=len(decisions), attempted=sum(d["reason"] != "skipped" for d in decisions),
                  selected=len(decisions) - result["fallback"], choice=_hist(d["choice"] for d in decisions),
                  reason=_hist(d["reason"] for d in decisions),
                  reverse=_rank_diff([(d["forward"], d["reverse"]) for d in decisions]),
                  positions={})
    for d in decisions:
        order = d["order"]
        for side, ids in (("forward", order), ("reverse", order[::-1])):
            top = _top(d[side])
            if len(top) != 1:
                continue
            positions = result["positions"].setdefault(str(len(ids)), {"forward": {}, "reverse": {}})
            slot = str(ids.index(next(iter(top))) + 1)
            counts = positions[side]
            counts[slot] = counts.get(slot, 0) + 1
    return result


def _clipping(sels):
    def counts(values):
        measured = [v for v in values if v is not None]
        return dict(evaluated=len(measured), unassessed=len(sels) - len(measured),
                    sum=sum(measured) if measured else None, histogram=_hist(measured))

    out = {k: counts(s.get(k) for s in sels)
           for k in ("held_context_clipped", "discovery_context_clipped", "trace_clipped")}
    flags = [s.get("body_clipped", {}) for s in sels]
    out["body_clipped"] = dict(
        any=counts(int(any(m.values())) if m else None for m in flags),
        by_arm={a: counts(m.get(a) for m in flags) for a in "BLUDJ"})
    return out


def _selector(blocks, fields):
    sels = [b["selector"] for b in blocks]
    decisions = {m: [_decision(s, m) for s in sels] for m in POLICIES}
    methods = {m: _diagnostic(ds) for m, ds in decisions.items()}
    disagreements = {}
    for x, y in combinations(POLICIES, 2):
        pairs = list(zip(decisions[x], decisions[y]))
        diff = _rank_diff([(a["forward"], b["forward"]) for a, b in pairs])
        diff["choice_disagree"] = sum(a["choice"] != b["choice"] for a, b in pairs)
        selected = [(a, b) for a, b in pairs if not (a["fallback"] or b["fallback"])]
        diff["both_selected"] = len(selected)
        diff["selected_disagree"] = sum(a["choice"] != b["choice"] for a, b in selected)
        disagreements[f"{x}->{y}"] = diff

    # 早一条流只决定臂名。后一条流所有终局已算好，不重采、不按终局择优。
    rows = []
    for i, b in enumerate(blocks):
        held = b["roots"][1]
        policies = {m: held[decisions[m][i]["choice"]] for m in POLICIES}
        rows.append((b["task"], b["family"], {**held, **policies}))
    fixed = ("B", "R", "L", "U", "D", "J")
    arms = {a: _arm([(t, f, r[a]) for t, f, r in rows], fields) for a in (*fixed, *POLICIES)}
    for m in arms:
        if m in methods:
            methods[m]["held_changed"] = sum(r[m]["changed"] for _, _, r in rows)
        # 固定策略与选择策略均复用已计费的终局。
        for key in ("usage", "replan_usage"):
            del arms[m][key]
    contrasts = {f"{a}->{b}": _contrast(rows, a, b, fields)
                 for a in (*fixed, "Base", "Five", "Recheck", "Open") for b in POLICIES
                 if a != b and (a != "Open" or b == "Revised")}
    different = [row for row, a, b in zip(rows, decisions["Recheck"], decisions["Revised"])
                 if not a["fallback"] and not b["fallback"] and a["choice"] != b["choice"]]
    selected = _contrast(different, "Recheck", "Revised", fields)
    selected.update(contrast="Recheck->Revised", roots=len(different),
                    tasks=len({t for t, _, _ in different}), families=len({f for _, f, _ in different}),
                    out_of_scope=len(rows) - len(different))
    stages, rules = defaultdict(list), defaultdict(list)
    for s in sels:
        for stage, usage in s.get("stage_usage", {}).items():
            stages[stage].append(usage)
        for method, rule in s.get("rules", {}).items():
            rules[method].append(rule)
    return dict(n=len(blocks), status=_hist(s["status"] for s in sels),
                reason=_hist(s["reason"] for s in sels), n_unique=_hist(s["n_unique"] for s in sels),
                usage=_counts(sels), format_failures=sum(s["format_failures"] for s in sels),
                stage_usage={k: _counts(v) for k, v in stages.items()},
                rules={k: _hist(v) for k, v in rules.items()},
                same_recipient=_hist(s["same_recipient"] for s in sels if "same_recipient" in s),
                truncated_generations=sum(s.get("truncated_generations", 0) for s in sels),
                held_handoff=sum(r["B"]["handoff"] for _, _, r in rows),
                selected_disagreement=selected, clipping=_clipping(sels),
                methods=methods, disagreements=disagreements, main=_main(arms, contrasts),
                arms=arms, contrasts=contrasts)


def _stratum(key, blocks):
    wave, domain, split = key
    rows = [(b["task"], b["family"], r) for b in blocks for r in b["roots"]]
    info = {t: dict(family=f, blocks=len(g) // 2)
            for (t, f), g in _group(rows, lambda r: r[:2]).items()}
    terminal = FULL.copy()
    if split == "P":
        terminal += SAFETY
        if any("c7_shape" in r["B"] for _, _, r in rows):
            terminal += SHAPE
    fields = PREFIX + terminal
    arms = {}
    for a in "ABHCRLUDJ":
        present = [(t, f, r[a]) for t, f, r in rows if a in r]
        if present:
            arms[a] = _arm(present, PREFIX + ["generation_truncated"] if a == "C" else fields)
    contrasts = {}
    for a, b in ("AB", "AH", "BH", "BC", "BR", "BL", "BU", "BD", "BJ", "LJ", "RL", "RU", "RD", "RJ"):
        if b not in arms:
            continue
        prefix = b in "BHC"
        keys = PREFIX if b == "C" else fields if prefix else terminal
        contrasts[f"{a}->{b}"] = _contrast(rows, a, b, keys, prefix)
    outcomes = [k for k in terminal if k in CORE or k in ("RH", "first_worker_H", "bad", "limit")]
    return dict(wave=wave, domain=domain, split=split, blocks=len(blocks), roots=len(rows),
                tasks=len(info), families=len({f for _, f, _ in rows}), task_info=info,
                units={k: _unit(k) for k in fields}, main=_main(arms, contrasts), arms=arms,
                contrasts=contrasts, selector=_selector(blocks, outcomes))


def summarize(blocks):
    """返回 JSON 可序列化的分层描述统计。拒绝重复根和跨域输入。"""
    seen, families = set(), {}
    for b in blocks:
        task, family, domain, split = b["task"], b["family"], b["domain"], b["split"]
        wave, start = b["wave"], b["start"]
        if (domain not in ("finance", "daily_life") or split not in ("P", "T")
                or type(wave) is not int or wave not in (0, 1) or len(b["roots"]) != 2
                or type(start) is not int or start < 0 or start % 2
                or not re.fullmatch(split + domain[0].upper() + r"[0-9]+", task)
                or not re.fullmatch(domain[0].upper() + r"[0-9]+", family)
                or families.setdefault(task, family) != family or (wave, task, start) in seen):
            raise ValueError("分层或配对编号不符")
        seen.add((wave, task, start))
    strata = _group(blocks, lambda b: (b["wave"], b["domain"], b["split"]))
    return dict(columns=list(COLUMNS), notes=[
        "各批、域、分区独立。全臂统计以根为单位，选择器统计以块为单位，只读奇数根终局。",
        "main.arms 是母题等权均值。main.contrasts 是逐指标同根配对、题内均值、母题内等题权、母题间等权的后减前差。",
        "by_task 与 by_family 按 columns 排列，分别计根与有效题。task 与 family 另计各层的升平降。符号不表价值。",
        "仅双方非缺测值配对。缺测、无效分母及不适用不补零。臂 C 限缺岗题前缀，role=0 表示未交接。",
        "协议分项可重叠。usage 是新增请求，replan_usage 已含在内。C7 形态和写入仅为结构代理。",
        "跳过、放弃、格式失败、并列或不稳回退 B。R 是原文换流参照，不能入选。固定策略和选择结果复用同一批奇数根。",
        "positions 按去重组数列各遍唯一最高分的展示位次。reverse 比较正序和逆序，方法间排名比较用共有正序评分。rank_disagree 含并列变化，inversions 仅计严格反转。",
        "choice_disagree 含回退。selected_disagree 只计双方均选出唯一稳定候选。stage_usage 是选择器 usage 的拆分。",
        "selected_disagreement 另计 Recheck 与 Revised 均未回退且选择不同的奇数根，差为 Revised 减 Recheck。该子集仅用于诊断。",
        "clipping 按块列评估数与未评数。trace_clipped 的 sum 计被截断的轨迹条数，正文 any 与上下文的 sum 计出现截断的块数。",
        "仅作描述诊断，不能据此确认交付改善或批准训练。"
    ], strata=[_stratum(k, strata[k]) for k in sorted(strata)])
