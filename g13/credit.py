"""G13 的 Router 优势计算。输入按轨迹连续展开，一行动作只对应一条响应。"""

from collections import defaultdict

import torch

_EPS = 1e-6


def _standardize(x):
    # veRL GRPO 用样本标准差。只有一个样本时采用均值 0、标准差 1。
    if x.numel() == 1:
        return x / (1 + _EPS)
    return (x - x.mean()) / (x.std() + _EPS)


def _g2po(group, diag):
    # 在单个重置场景内计算。一次访问是一条记录，重复访问也计入状态价值。
    visits = defaultdict(list)
    owner = defaultdict(set)
    values = defaultdict(float)
    outcomes, penalties, states, next_states = [], [], [], []
    for i, traj in enumerate(group):
        reward = 10.0 * traj["score"]
        turns = traj["turns"]
        for j, turn in enumerate(turns):
            state = turn["state"]
            visits[state].append(len(states))
            owner[state].add(i)
            values[state] += reward * 0.95 ** (len(turns) - j)
            states.append(state)
            next_states.append(turns[j + 1]["state"] if j + 1 < len(turns) else None)
            outcomes.append(reward)
            penalties.append(0.0 if turn["valid"] else 0.1)

    diag["g2po_states"] += len(visits)
    shared = {s for s in owner if len(owner[s]) > 1}
    diag["g2po_shared_turns"] += sum(len(visits[s]) for s in shared)
    diag["g2po_shared_later_turns"] += sum(
        s["state"] in shared for traj in group for s in traj["turns"][1:]
    )
    for s, indices in visits.items():
        values[s] /= len(indices)

    # 终局分按动作行重复。惩罚只进入该行的结局分和同状态比较，不进入原始状态价值或增益。
    episode = _standardize(
        torch.tensor(outcomes, dtype=torch.float32) - torch.tensor(penalties, dtype=torch.float32)
    )
    successor = [values[s] if s is not None else r for s, r in zip(next_states, outcomes)]
    local = torch.zeros_like(episode)
    adjusted = torch.tensor(successor, dtype=torch.float64) - torch.tensor(
        penalties, dtype=torch.float64
    )
    for indices in visits.values():
        if len(indices) > 1:
            local[indices] = _standardize(adjusted[indices]).float()
    gain = torch.tensor([v - values[s] for v, s in zip(successor, states)], dtype=torch.float32)
    if gain.numel() > 1:
        local += _standardize(gain)
    return episode + local


def _procredit(group, base, diag):
    # 有观测时保持 task/keep。整组缺少动作后进度时改用二值 GRPO。
    observed = sum(t["progress"] is not None for tr in group for t in tr["turns"])
    diag["procredit_observed_turns"] += observed
    if not observed:
        diag["procredit_fallback_groups"] += 1
        return base

    totals, returns = [], []
    for tr in group:
        prev = tr["initial"] if tr["initial"] is not None else 0.0
        rewards = []
        for i, turn in enumerate(tr["turns"]):
            now = turn["progress"] if turn["progress"] is not None else prev
            rewards.append(0.5 * (now - prev))
            diag["procredit_delta_turns"] += int(now != prev)
            if i + 1 < len(tr["turns"]):
                diag["procredit_intermediate_observed_turns"] += int(turn["progress"] is not None)
                diag["procredit_intermediate_delta_turns"] += int(now != prev)
            prev = now
        rewards[-1] += tr["score"]
        # 与作者按轮末写入 float32 分数、用 float64 汇总的次序一致。
        r = torch.tensor(rewards, dtype=torch.float32).double()
        totals.append(r.sum())
        returns.append(r.flip(0).cumsum(0).flip(0))

    totals = torch.stack(totals)
    tied = bool(totals.max() - totals.min() < 1e-5)
    episode = torch.zeros_like(totals) if tied else _standardize(totals)
    rtg = torch.cat(returns).float()
    step = rtg - rtg.mean()
    diag["procredit_tied_groups"] += int(tied)
    diag["procredit_tied_signal_groups"] += int(tied and (step.abs() > _EPS).any())
    return torch.cat([x.expand_as(r) for x, r in zip(episode, returns)]).float() + step


def _ocsd(trajectories, base, mask, old_log_probs, score_views, diag):
    old = old_log_probs.to(mask.device, dtype=torch.float32).masked_fill(~mask, 0.0)
    if not torch.isfinite(old).all():
        raise ValueError("nonfinite old_log_probs on response tokens")
    nll = (-old.sum(-1) / mask.sum(-1)).cpu().numpy()
    selected = []
    offset = 0
    future = eligible = 0
    for tr in trajectories:
        rows = [offset + k for k, t in enumerate(tr["turns"]) if t["future"].strip()]
        future += len(rows)
        eligible_here = abs(base[offset].item()) > _EPS and bool(rows)
        if "src" in tr:
            for name, x in (
                ("future", len(rows)),
                ("eligible", len(rows) if eligible_here else 0),
                ("selected", (len(rows) + 4) // 5 if eligible_here else 0),
            ):
                k = tr["src"] + "_" + name
                diag[k] = diag.get(k, 0) + x
        if eligible_here:
            eligible += len(rows)
            count = (len(rows) + 4) // 5
            # 和原版相同，先按每轨迹的平均 token NLL 降序选步，再恢复展平行序。
            ranks = nll[rows].argsort()[::-1][:count]
            selected.extend(sorted(rows[i] for i in ranks))
        offset += len(tr["turns"])

    diag.update(
        ocsd_future_turns=future,
        ocsd_eligible_turns=eligible,
        ocsd_selected_turns=len(selected),
        ocsd_scored_tokens=0,
    )
    result = base.to(mask.device)[:, None] * mask
    if selected:
        if score_views is None:
            raise ValueError("OCSD requires score_views for selected turns")
        active = mask[selected]
        diag["ocsd_scored_tokens"] = int(active.sum())
        full, ablated = score_views(selected)
        if full.shape != active.shape or ablated.shape != active.shape:
            raise ValueError("OCSD views must align with selected responses")
        residual = (full.to(result) - ablated.to(result)).masked_fill(~active, 0.0)
        if not torch.isfinite(residual).all():
            raise ValueError("nonfinite OCSD log probabilities on response tokens")
        result[selected] *= 1.0 + 0.5 * result[selected].sign() * torch.tanh(0.5 * residual)
    return result


@torch.no_grad()
def advantages(method, trajectories, mask, old_log_probs, score_views=None):
    """返回 [动作数, 响应宽度] 的 float32 优势及匿名计数。详见 CREDIT.md。"""
    if method not in ("grpo", "g2po", "ocsd", "procredit"):
        raise ValueError("unknown advantage estimator")
    if not trajectories or mask.ndim != 2 or mask.shape != old_log_probs.shape:
        raise ValueError("need trajectories and matching 2D mask/log probabilities")
    groups = defaultdict(list)
    order = defaultdict(list)
    n = invalid = 0
    for tr in trajectories:
        turns, uid = tr["turns"], tr["uid"]
        if not turns or not isinstance(uid, str) or not uid or tr["score"] not in (0, 1):
            raise ValueError("need nonempty trajectory, uid and binary score")
        if method == "procredit":
            for v in [tr["initial"]] + [t["progress"] for t in turns]:
                if v is not None and not 0.0 <= v <= 1.0:
                    raise ValueError("progress outside [0,1]")
        for t in turns:
            if not isinstance(t["state"], str) or not isinstance(t["valid"], bool):
                raise ValueError("expected a visible state string and boolean validity")
            invalid += int(not t["valid"])
        groups[uid].append(tr)
        order[uid].extend(range(n, n + len(turns)))
        n += len(turns)
    active = mask.bool()
    if n != mask.shape[0] or not active.any(-1).all() or not (mask == active).all():
        raise ValueError("need one nonempty binary response mask row per turn")

    diag = dict(groups=len(groups), trajectories=len(trajectories), turns=n, invalid_turns=invalid)
    if method == "g2po":
        diag.update(g2po_states=0, g2po_shared_turns=0, g2po_shared_later_turns=0)
    if method == "procredit":
        diag.update(
            procredit_observed_turns=0,
            procredit_delta_turns=0,
            procredit_fallback_groups=0,
            procredit_intermediate_observed_turns=0,
            procredit_intermediate_delta_turns=0,
            procredit_tied_groups=0,
            procredit_tied_signal_groups=0,
        )

    # 标量统计在 CPU 完成，按原行序广播后只保留 Router 响应 token。
    base = torch.empty(n, dtype=torch.float32)
    rows = torch.empty_like(base)
    for uid, group in groups.items():
        scores = torch.tensor([t["score"] for t in group], dtype=torch.float32)
        z = _standardize(scores)
        group_base = torch.cat([x.expand(len(t["turns"])) for x, t in zip(z, group)])
        base[order[uid]] = group_base
        src = group[0].get("src")
        if any(t.get("src") != src for t in group):
            raise ValueError("mixed source group")
        before = diag.copy()
        if method == "g2po":
            rows[order[uid]] = _g2po(group, diag)
        elif method == "procredit":
            rows[order[uid]] = _procredit(group, group_base, diag)
        else:
            rows[order[uid]] = group_base
        if src and method in ("ocsd", "g2po", "procredit"):
            metrics = dict(
                g2po=("g2po_shared_later_turns",),
                ocsd=(),
                procredit=(
                    "procredit_intermediate_observed_turns",
                    "procredit_intermediate_delta_turns",
                    "procredit_fallback_groups",
                ),
            )
            values = {
                "groups": 1,
                "trajectories": len(group),
                "turns": len(order[uid]),
                "mixed": int(scores.max() != scores.min()),
            }
            values.update({k: diag[k] - before[k] for k in metrics[method]})
            for key, v in values.items():
                field = src + "_" + key
                diag[field] = diag.get(field, 0) + v

    if method == "ocsd":
        result = _ocsd(trajectories, base, active, old_log_probs, score_views, diag)
    else:
        result = rows.to(mask.device)[:, None] * active
    delta = result - base.to(mask.device)[:, None] * active
    diag["nonzero_turns"] = int((result.abs() > _EPS).any(-1).sum())
    changed = (delta.abs() > _EPS).any(-1)
    diag["changed_turns"] = int(changed.sum())
    if method in ("ocsd", "g2po", "procredit"):
        for uid, group in groups.items():
            if "src" in group[0]:
                k = group[0]["src"] + "_changed"
                diag[k] = diag.get(k, 0) + int(changed[order[uid]].sum())
    return result, diag
