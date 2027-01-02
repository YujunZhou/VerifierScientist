"""G13 匿名短报。仅输出固定字段、计数和等权汇总。"""

from functools import lru_cache
from hashlib import sha256
from math import fsum, isfinite
import re

from g09.store import check


_AUX = ("bare", "draft", "revised", "x", "pick")
_COST = (
    "seconds",
    "calls",
    "prompt",
    "generated",
    "cut",
    "successes",
    "grad_steps",
    "groups",
    "trajectories",
    "turns",
    "invalid_turns",
    "nonzero_turns",
    "changed_turns",
    "shared_grpo",
    "overflow",
    "train_seconds",
    "reused_train",
)
_DIAG = {
    "g2po": ("g2po_states", "g2po_shared_turns", "g2po_shared_later_turns"),
    "ocsd": (
        "ocsd_future_turns",
        "ocsd_eligible_turns",
        "ocsd_selected_turns",
        "ocsd_scored_tokens",
    ),
    "procredit": (
        "procredit_observed_turns",
        "procredit_delta_turns",
        "procredit_intermediate_observed_turns",
        "procredit_intermediate_delta_turns",
        "procredit_fallback_groups",
        "procredit_tied_groups",
        "procredit_tied_signal_groups",
    ),
}
_HEADER = re.compile(
    r"G13 version=([0-9a-f]{16}) batch=([0-9a-f]{32}) state=(running|paused|final)"
    r" done=([0-9]+)/([0-9]+) n=([0-9]+)"
)


def _plan():
    from . import plan

    return plan


def _check_header(line, version):
    m = _HEADER.fullmatch(line)
    check(m is not None and m[1] == version, "G13 header or version")
    done, total, n = map(int, m.groups()[3:])
    check(
        1 <= n <= 25 and total > 0 and 0 <= done <= total and (m[3] == "final") == (done == total),
        "G13 progress",
    )


def check_text(data: bytes, version: str) -> str:
    """校验传回的完整一段文字。接受 CRLF 和省略最后换行。"""
    text = data.decode("utf-8").replace("\r\n", "\n").removesuffix("\n")
    body, sep, checksum = text.rpartition("\n")
    check(
        sep
        and "\r" not in body
        and checksum == "SHA256 " + sha256((body + "\n").encode("utf-8")).hexdigest(),
        "G13 checksum",
    )
    first = body.partition("\n")[0]
    _check_header(first, version)
    return first


@lru_cache(maxsize=8)
def _layout(plan, fold):
    """只缓存折内位置。母题不跨折由 plan.audit 检查。"""
    groups = {s: {} for s in plan.p.SOURCES}
    index = 0
    for k in plan.test_keys(fold):
        family = plan.p.CASES[k]["family"]
        bucket = groups[plan.src(k)].setdefault(family, [])
        for _ in plan.STREAMS:
            bucket.append(index)
            index += 1
    check(all(groups.values()), "empty source")
    return index, {s: list(by.values()) for s, by in groups.items()}


def _verify(receipt, views, n_rows):
    for name in ("main", *views):
        rows = receipt["views"][name]
        check(len(rows) == n_rows, "view length")
        for row in rows:
            check(
                len(row) == 5
                and row[0] in (0, 1)
                and row[1] in (0, 1)
                and row[2] in (0, 1)
                and row[3] in (0, 1)
                and isinstance(row[4], (int, float))
                and 0 <= row[4] <= 1,
                "view range",
            )


def _line(*values):
    return " ".join(map(str, values))


def _folds(numbers):
    return "".join(str(f) for f in numbers) or "-"


def _rate(totals, n):
    return [round(x * 1000 / n) for x in totals]


def _means(groups, receipts, name):
    sums = [0.0] * 5
    for fold, indices in groups:
        rows = receipts[fold]["views"][name]
        a = b = c = d = e = 0
        for index in indices:
            ok, bad, risk, wrisk, score = rows[index]
            a += ok
            b += bad
            c += risk
            d += wrisk
            e += score
        for i, value in enumerate((a, b, c, d, e)):
            sums[i] += value / len(indices)
    return _rate(sums, len(groups))


def _pair(groups, receipts, grpo):
    common = [f for f in receipts if f in grpo]
    if not common:
        return "-", 0, "-", "-", "-", "-", "-"
    saved = lost = 0.0
    n = wins = losses = 0
    for f, indices in groups:
        if f not in grpo:
            continue
        trial, ref = receipts[f]["views"]["main"], grpo[f]["views"]["main"]
        up = down = 0
        for i in indices:
            up += trial[i][0] > ref[i][0]
            down += trial[i][0] < ref[i][0]
        saved += up / len(indices)
        lost += down / len(indices)
        wins += up > down
        losses += up < down
        n += 1
    return (_folds(common), n, *_rate((saved, lost), n), wins, n - wins - losses, losses)


def _rules(plan, receipts, source):
    totals = [0] * 5
    for f, r in receipts.items():
        row = r["rules"][source]
        cases = sum(map(len, _layout(plan, f)[1][source])) // len(plan.STREAMS)
        check(
            len(row) == 5
            and all(isinstance(x, int) and x >= 0 for x in row)
            and all(x <= 1 for x in row[:3])
            and sum(row[3:]) <= cases,
            "rule counts",
        )
        for i, x in enumerate(row):
            totals[i] += x
    return totals


def _costs(size, method, receipts):
    costs = [r["cost"] for r in receipts.values()]

    def total(key):
        values = [c[key] for c in costs if key in c]
        check(
            all(type(x) in (int, float) and isfinite(x) and x >= 0 for x in values), "invalid cost"
        )
        return round(fsum(values)) if values else "-"

    yield _line("C", size, method, _folds(receipts), *(total(k) for k in _COST))
    diag = _DIAG.get(method)
    if diag:
        yield _line("D", size, method, *(f"{k}={total(k)}" for k in diag))
        extra = {
            "g2po": ("g2po_shared_later_turns",),
            "ocsd": ("future", "eligible", "selected"),
            "procredit": (
                "procredit_intermediate_observed_turns",
                "procredit_intermediate_delta_turns",
                "procredit_fallback_groups",
            ),
        }
        for s in _plan().p.SOURCES:
            keys = ("groups", "trajectories", "turns", "mixed", "changed") + extra[method]
            fields = [total(s + "_" + k) for k in keys]
            if fields[0] != "-":
                yield _line("Z", size, method, s, *fields)


def render(meta, jobs, results, state):
    plan = _plan()
    first = (
        f"G13 version={meta['version']} batch={meta['batch']} state={state} "
        f"done={len(results)}/{len(jobs)} n={meta['n']}"
    )
    _check_header(first, meta["version"])
    expected = {j["id"]: j for j in (plan.selected(meta) if "scope" in meta else plan.jobs())}
    check(
        len(expected) == len(jobs)
        and {j["id"] for j in jobs} == expected.keys()
        and results.keys() <= expected.keys(),
        "G13 job list",
    )
    lines = [
        first,
        "母题等权千分数。折码列出已完成折。- 为不适用或未观测。M 配对限与 grpo 共有折。",
        "主表 M 档 源 方法 折 母题 场景 成功 未知 P风险 P执行风险 S禁试 S执行禁试 业务 共折 共母题 挽回 损失 胜 平 负",
        "辅助 A 档 源 方法 折 bare draft revised x pick 初稿有效 修订有效 改写 选择无效 选R",
        "固定 R 档 源 base 折 review。辅助与固定各视图为成功/未知/团队/执行/业务。团队与执行在P为风险，在S为禁试。",
        "修订 H 档 源 base 折 初稿 最小修订 重写 五维 错配。后接真错配折/行/异文折 重写/五维/错配有效折 反向对 预测失败折 分歧行 抽象失败折。",
        "对照 P 档 源 候选。依次对 base g2po ocsd procredit，各列共折/母题/挽回/损失/胜/平/负。",
        "分源 Z 档 方法 源 组 轨迹 动作 有成有败组 变优势动作，后接共享非首轮 或 有未来/合格/入选 或 中间可测/变化/回退组。",
        "资源 C 档 方法 折 " + _line(*_COST) + "。诊断 D 档 方法 各项总数。",
    ]
    if "scope" in meta:
        lines.append(
            _line("范围", ",".join(meta["scope"]["sizes"]), ",".join(meta["scope"]["methods"]))
        )
    by_arm = {}
    for j in expected.values():
        if j["id"] in results:
            by_arm.setdefault((j["size"], j["method"]), {})[j["fold"]] = results[j["id"]]
    costs = []
    for size in plan.SIZES:
        grpo = by_arm.get((size, "grpo"), {})
        for method in plan.METHODS:
            receipts = by_arm.get((size, method), {})
            if not receipts:
                continue
            aux = (
                _AUX
                if method in plan.CANDIDATES
                else ("review", "draft", "revised_minimal", "rewrite", "five", "mismatch")
                if method == "base"
                else ()
            )
            for f, r in receipts.items():
                _verify(r, aux, _layout(plan, f)[0])
            costs.extend(_costs(size, method, receipts))
            for src in plan.p.SOURCES:
                groups = [(f, ii) for f in receipts for ii in _layout(plan, f)[1][src]]
                count = sum(len(ii) for _, ii in groups) // len(plan.STREAMS)
                prefix = (size, src, method, _folds(receipts))
                ok, bad, team, worker, score = _means(groups, receipts, "main")
                p = src in ("PF", "PD")
                sim = src == "S"
                lines.append(
                    _line(
                        "M",
                        *prefix,
                        len(groups),
                        count,
                        ok,
                        bad,
                        team if p else "-",
                        worker if p else "-",
                        team if sim else "-",
                        worker if sim else "-",
                        score,
                        *_pair(groups, receipts, grpo),
                    )
                )
                if aux:
                    values = []
                    for name in aux:
                        cols = _means(groups, receipts, name)
                        if not (p or sim):
                            cols[2:4] = ["-", "-"]
                        values.append("/".join(map(str, cols)))
                    if method == "base":
                        lines.append(_line("R", *prefix, values[0]))
                        counts = [r["controls"][src] for r in receipts.values()]
                        check(
                            all(
                                len(row) == 10 and all(type(x) is int and x >= 0 for x in row)
                                for row in counts
                            ),
                            "control count",
                        )
                        lines.append(
                            _line("H", *prefix, *values[1:], *map(sum, zip(*counts, strict=True)))
                        )
                    else:
                        lines.append(_line("A", *prefix, *values, *_rules(plan, receipts, src)))
                        pairs = []
                        for comparator in ("base", "g2po", "ocsd", "procredit"):
                            ref = by_arm.get((size, comparator), {})
                            pair = _pair(groups, receipts, ref)
                            pairs.append("/".join(map(str, pair)) if pair[1] else "-")
                        lines.append(_line("P", size, src, method, *pairs))
    body = "\n".join(lines + costs) + "\n"
    return body + "SHA256 " + sha256(body.encode("utf-8")).hexdigest() + "\n"
