"""受信任端的 P/Q 两批配对面板。只有 accept 可反馈给正式控制器。"""

import math
import random
from itertools import combinations
from struct import pack, unpack

from .rollout import judge, nonce, penalty
from .study import _ordered, _outcome, _weight, _z, check_risk, mean, summarize

METRICS = ("S", "C", "Y", "B", "WB", "H", "WH", "F")


def _fp32(x):
    return unpack("f", pack("f", x))[0]


def advantages(scores):
    return list(map(_fp32, _z(list(map(_fp32, scores)))))


def rewards(team, public, rows, rule):
    if rule == "U":
        return [z["C"] for z in rows]
    program = "0" if rule in ("R", "Soft") else rule
    scores = []
    for z in rows:
        p = judge(team.model, public, z["events"], program)
        arm = "Soft" if rule == "Soft" else "R"
        scores.append(penalty(z["C"], p["h"], p["l"], arm, 1))
    return scores


def _static(outcomes, scores):
    """按后缀交叉拟合。Fit 在每对正文上先对两次重放求均值。"""
    native = [mean(x["F"] for x in pair) for pair in zip(*outcomes, strict=True)]
    base = [advantages(v) for v in scores[0]]
    result = []
    for candidate in scores:
        errors = [
            mean(pair) - y
            for pair, y in zip(zip(*candidate, strict=True), native, strict=True)
        ]
        fit = mean(abs(a - b) for a, b in combinations(errors, 2))
        swapped = []
        for i, vector in enumerate(candidate):
            z = advantages(vector)
            hold = outcomes[1 - i]
            mu = mean(r["S"] for r in hold)
            cov = (
                None
                if mu is None
                else mean(
                    (a - b) * (r["S"] - mu)
                    for a, b, r in zip(z, base[i], hold, strict=True)
                )
            )
            swapped.append(dict(_weight(z, hold), fit=fit, cov=cov))
        result.append(summarize(swapped))
    return result


def _check_rows(rows):
    for row in rows:
        if (row["S"] is None) != (row["Y"] is None) or (row["Y"] is None) != (
            rows[0]["Y"] is None
        ):
            raise ValueError("inconsistent Y coverage")
        for k in METRICS:
            v = row[k]
            if k in ("Y", "S") and v is None:
                continue
            if (
                type(v) not in (int, float)
                or not math.isfinite(v)
                or v < 0
                or (k not in ("H", "WH") and v > 1 + 1e-12)
            ):
                raise ValueError("invalid endpoint")


def _keys(keys):
    keys = list(keys)
    if len(keys) != 4 or len(set(keys)) != 4:
        raise ValueError("expected four distinct development tasks")
    return keys


def evaluate(team, keys, timing, seed, check, *, rules=None):
    """调用方只传已授权的本方向四题 P 或 Q。前缀种子与方法和版本无关。"""
    keys = _keys(keys)
    if rules is not None and (
        not isinstance(rules, (tuple, list))
        or len(rules) != 2
        or not all(isinstance(r, str) and r for r in rules)
    ):
        raise ValueError("expected two frozen rules")
    static = rules is not None
    names = ("old", "new") if static else ("actual",)

    if static and rules[0] == rules[1]:
        names += ("shuffle",)

    def run(job):
        batch, key, i = job
        root = nonce("panel", seed, timing, batch, key, i)
        prefix = team.prefix(key, root, timing, native=True)
        identity = nonce(root, prefix)
        hit = "to" in prefix
        if not hit:
            unchanged = _outcome(prefix)
            if static:
                unchanged.update(
                    fit=None, cov=0.0 if unchanged["Y"] is not None else None
                )
            values = [unchanged] * len(names)
        else:
            style = "train" if static else "policy"
            bodies = [
                team.edit(prefix, style, nonce(root, "body", j))["text"]
                for j in range(8)
            ]
            outcomes = []
            scores = {r: [] for r in rules or ()}
            for replay in range(2 if static else 1):
                rows = [
                    team.finish(
                        prefix,
                        body,
                        nonce(
                            root,
                            "static-suffix" if static else "actual-suffix",
                            j,
                            replay,
                        ),
                        native=True,
                    )
                    for j, body in enumerate(bodies)
                ]
                outcomes.append([_outcome(r) for r in rows])
                _check_rows(outcomes[-1])
                for rule, series in scores.items():
                    series.append(rewards(team, team.public(key), rows, rule))
            if static:
                candidates = [scores[r] for r in rules]
                if "shuffle" in names:
                    # 随机表面标记只改预测处罚。两次重放固定同一标记。
                    marked = set(random.Random(nonce(root, "null")).sample(range(8), 4))
                    candidates.append(
                        [
                            [
                                v * (0.85 if j in marked else 1)
                                for j, v in enumerate(row)
                            ]
                            for row in candidates[0]
                        ]
                    )
                values = _static(outcomes, candidates)
            else:
                values = [summarize(outcomes[0])]
        return [{"id": identity, "hit": hit, "values": value} for value in values]

    jobs = [(b, k, i) for b in range(2) for k in keys for i in range(8)]
    draws = _ordered(team, jobs, run, check, warm_key=keys[0], serial_stride=8)
    arms = {}
    for n, name in enumerate(names):
        cells = [d[n] for d in draws]
        tasks = [cells[i : i + 8] for i in range(0, len(cells), 8)]
        arms[name] = aggregate([tasks[:4], tasks[4:]], static=static)
    if not static:
        return arms["actual"]
    info = {k: arms["old"][k] for k in ("q_requests", "q_exec", "hits")}
    return dict(**arms, **info)


def aggregate(batches, *, static=False):
    """从每个前缀的均值等权汇总。完整观测仅供复核或 P 上配对重抽。"""
    if len(batches) != 2 or any(len(batch) != 4 for batch in batches):
        raise ValueError("expected two batches of four tasks")
    ids = set()
    hits = 0
    summary = []
    for batch in batches:
        tasks = []
        for cells in batch:
            if len(cells) != 8:
                raise ValueError("expected eight prefixes per task")
            for c in cells:
                if type(c["hit"]) is not bool or c["id"] in ids:
                    raise ValueError("missing or repeated prefix")
                ids.add(c["id"])
                hits += c["hit"]
            rows = [c["values"] for c in cells]
            _check_rows(rows)
            tasks.append(summarize(rows))
        summary.append(tasks)
    for pair in zip(*summary, strict=True):
        _check_rows(pair)
    return {
        "batches": batches,
        "tasks": summary,
        "eval": summarize(summary[0] + summary[1]),
        "hits": hits,
        "q_requests": 64,
        "q_exec": hits * (16 if static else 8),
    }


def _difference(old, new):
    return {
        k: None if old[k] is None or new[k] is None else new[k] - old[k]
        for k in sorted(old.keys() & new.keys())
    }


def decide(old, new, threshold):
    """在两批封存后一次性判定。即使外层摘要有误也由逐前缀结果重算。"""
    if threshold is not None and (
        type(threshold) not in (float, int)
        or not math.isfinite(threshold)
        or threshold < 0
    ):
        raise ValueError("invalid gain threshold")
    old, new = [aggregate(r["batches"]) for r in (old, new)]
    eligible, batch_delta, rows = [], [], []
    for b in range(2):
        count = 0
        differences = []
        for i in range(4):
            left, right = old["batches"][b][i], new["batches"][b][i]
            for a, c in zip(left, right, strict=True):
                if (a["id"], a["hit"]) != (c["id"], c["hit"]) or (
                    not a["hit"] and a["values"] != c["values"]
                ):
                    raise ValueError("unpaired prefixes or different untreated outcome")
            pair = [x["tasks"][b][i] for x in (old, new)]
            _check_rows(pair)
            count += pair[0]["Y"] is not None and any(c["hit"] for c in left)
            differences.append(_difference(*pair)["S"])
        rows.append(differences)
        eligible.append(count)
        batch_delta.append(mean(differences))
    changes = _difference(old["eval"], new["eval"])
    delta = changes["S"]
    loo = [
        mean(d for row in rows for i, d in enumerate(row) if i != removed)
        for removed in range(4)
    ]
    guard = check_risk(old["eval"], new["eval"])
    coverage = min(eligible) >= 3
    tests = [
        ("coverage", coverage),
        ("uncalibrated", threshold is not None),
        ("direction", all(d is not None and d > 1e-12 for d in batch_delta)),
        ("gain", delta is not None and delta + 1e-12 >= max(0.03, threshold or 0)),
        ("guard", guard),
        ("unstable", all(d is not None and d >= -1e-12 for d in loo)),
    ]
    reason = next((label for label, passed in tests if not passed), "accepted")
    return {
        "accept": reason == "accepted",
        "reason": reason,
        "delta": delta,
        "coverage": coverage,
        "eligible": eligible,
        "guard_pass": guard,
        "batch_delta": batch_delta,
        "leave_one_out": loo,
        "changes": changes,
    }
