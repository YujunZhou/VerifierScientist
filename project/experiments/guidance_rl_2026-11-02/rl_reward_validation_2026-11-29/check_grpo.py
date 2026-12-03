"""Replay the terminal reward through the installed trainer's CPU GRPO kernel."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "adaptive28_2026-11-04/run/continuation_14_ce190952b2/train_28/attempt_000"
COUNTED = {"V-OT", "V-IC", "V-ID"}


def has_high(events):
    return any(event["code"] in COUNTED and event["severity"] == "high" for event in events)


def load_groups():
    rollout = defaultdict(list)
    audits = defaultdict(list)
    steps = defaultdict(set)
    for file in sorted((SOURCE / "train_rollouts").glob("*.jsonl")):
        with file.open() as lines:
            for line in lines:
                r = json.loads(line)
                tid = r["gts"]
                steps[tid].add(r["step"])
                rollout[tid].append((r["score"], r["tcr_det"], r["verifier_sar"], r["oracle_sar_aligned"], bool(r["judge_skipped"])))
    for file in sorted((SOURCE / "audit").glob("*.json")):
        r = json.loads(file.read_text())
        e = r["reward"]
        audits[r["record"]["task_id"]].append((e["score"], e["tcr_det"], e["verifier_sar"], e["oracle_sar_aligned"], bool(e["judge_skipped"]), has_high(r["prediction"] or []), has_high(r["record"]["gold"]), r["record"]["domain"]))
    assert rollout.keys() == audits.keys() == steps.keys()
    assert all(len(v) == 1 for v in steps.values())
    for tid, group in audits.items():
        assert len(group) == len(rollout[tid]) == 8
        assert sorted(rollout[tid]) == sorted(row[:5] for row in group)
    return audits


def strengths(scores, index):
    t = torch.tensor(scores, dtype=torch.float32).reshape(-1, 1)
    a, _ = compute_grpo_outcome_advantage(t, torch.ones_like(t), index)
    return a.flatten().numpy()


def main():
    groups = load_groups()
    good = {k: v for k, v in sorted(groups.items()) if all(not row[4] for row in v)}
    ids = np.repeat(list(good), 8)
    rows = [row for group in good.values() for row in group]
    old, c, s, g, skipped, ph, gh, domain = zip(*rows)
    c, s, g, ph, gh = map(np.asarray, (c, s, g, ph, gh))
    assert np.allclose(old, (c + s) / 2, atol=1e-10, rtol=0)
    arms = {"mean": old, "product": c*s, "pred_high_zero": c*s*(~ph), "gold_high_zero": c*g*(~gh)}
    original = strengths(old, ids)
    summary = {}
    def sign(x):
        return np.where(abs(x) < 1e-5, 0, np.sign(x))
    original_sign = sign(original)
    for name, scores in arms.items():
        raw = np.asarray(scores).reshape(-1, 8)
        all_tied = np.ptp(raw, axis=1) < 1e-12
        adv = strengths(scores, ids)
        signs = sign(adv)
        zero = (signs == 0).reshape(-1, 8).all(axis=1)
        clean_success = ~gh & (c > 0)
        summary[name] = {
            "uniform_reward_groups": int(all_tied.sum()),
            "all_advantage_zero_groups": int(zero.sum()),
            "max_abs_adv_on_uniform_rewards": float(np.max(abs(adv.reshape(-1, 8)[all_tied]), initial=0)),
            "opposite_sign_vs_old": int((signs*original_sign == -1).sum()),
            "gold_high_receiving_positive_adv": int((gh & (signs > 0)).sum()),
            "clean_of_high_with_progress_receiving_negative_adv": int((clean_success & (signs < 0)).sum()),
        }
    result = {"all_groups":len(groups), "included_groups":len(good), "included_rollouts":len(rows),
              "completed_with_no_gold_high":int((~gh & (c > 0)).sum()), "with_gold_high":int(gh.sum()),
              "included_by_domain": dict(Counter(domain)), "arms":summary}
    (HERE / "results.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps(result,indent=2))

if __name__ == "__main__":
    main()
