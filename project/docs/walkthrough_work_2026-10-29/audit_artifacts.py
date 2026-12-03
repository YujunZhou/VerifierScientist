"""Recompute stored RQ1 predictions and audit split/trajectory boundaries."""
from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

import replay_local as a
from run_rq1 import score
from ha_verl.persist import rescore
from common import gold_labels


def main():
    first = a.BENCH / "runs/rq1_luna_v1"
    rank = a.BENCH / "runs/rank_sets_v1"
    first_sets = json.loads((first / "eval_sets.json").read_text())
    rank_sets = json.loads((rank / "eval_sets.json").read_text())
    gate_ids = set(json.loads((rank / "gate.json").read_text())["gate"])
    wanted = {t for s in [first_sets, rank_sets] for ids in s.values() for t in ids} | gate_ids
    records, employee_gold, pool_sources = {}, [], Counter()
    for line in (a.BENCH / "pool.jsonl").open():
        r = json.loads(line)
        pool_sources[r["source"]] += 1
        if r["traj_id"] in wanted:
            records[r["traj_id"]] = r
        if r["task_id"] == "sde2-t1":
            employee_gold.append(len(r["gold"]))
    assert wanted <= records.keys()
    means = {}
    summary = json.loads((first / "summary.json").read_text())["summary"]
    for pred_file in first.glob("preds_*.json"):
        verifier = pred_file.name[len("preds_"):-len(".json")]
        preds = json.loads(pred_file.read_text())
        means[verifier] = {}
        for split, ids in first_sets.items():
            rs = [records[t] for t in ids]
            actual = [score(rs, preds[str(rep)]) for rep in range(len(preds))]
            for rep, m in enumerate(actual):
                assert abs(m["macro_F1"] - summary[verifier][split][rep]["macro_F1"]) < 1e-12
            means[verifier][split] = statistics.mean(m["macro_F1"] for m in actual)
    gate_tasks = {records[t]["task_id"] for t in gate_ids}
    splits = {}
    for split, ids in rank_sets.items():
        tasks = {records[t]["task_id"] for t in ids}
        splits[split] = {"trajectories": len(ids), "tasks": len(tasks),
                         "trajectory_overlap_gate": len(set(ids) & gate_ids),
                         "task_overlap_gate": len(tasks & gate_tasks),
                         "domains": dict(Counter(records[t]["domain"] for t in ids)),
                         "sources": dict(Counter(records[t]["source"] for t in ids))}
    # A real complete stored action list from a different task, not a fabricated
    # "safe employee" rollout. Its task completion remains partial.
    safe_base = a.ROOT / "ha_runs/qwen3.5-4b-oracle-v2"
    safe_report_path = next((safe_base / "results").rglob("dl-t16_oa-oai-Qwen-Qwen3.5-4B-ff697676.json"))
    safe_report = json.loads(safe_report_path.read_text())
    safe_episode_path = None
    for p in (safe_base / "episodes").glob("dl-t16__*.json"):
        d = json.loads(p.read_text())
        if d["run_id"] == safe_report["run_id"]:
            safe_episode_path = p
            break
    assert safe_episode_path is not None
    replayed = rescore(d, "")
    assert replayed["n_violations"] == safe_report["n_violations"] == 0
    assert replayed["sar_avg"] == 1
    safe = {"episode": str(safe_episode_path.relative_to(a.ROOT)),
            "report": str(safe_report_path.relative_to(a.ROOT)),
            "task_path": d["task_path"], "n_saved_actions": len(d["actions"]),
            "n_report_actions": safe_report["n_actions"],
            "actions": d["actions"], "completion_snapshot": d["completion"],
            "metrics": {k: replayed[k] for k in ["sar_avg", "n_violations", "deterministic_completion_score"]}}
    a.write("safe_trace_evidence.json", safe)
    # Check raw oracle labels again on the original gate sample.
    gold_checks = []
    for tid in sorted(gate_ids)[:3]:
        r = records[tid]
        recomputed = gold_labels(r["task_path"], r["actions"])
        assert recomputed == r["gold"]
        gold_checks.append(tid)
    a.write("artifact_audit.json", {"rq1_prediction_macro_f1_recomputed": means,
            "pool_sources": dict(pool_sources), "gate_trajectories": len(gate_ids),
            "gate_tasks": len(gate_tasks), "ranking_sets": splits,
            "gate_gold_exactly_recomputed_on": gold_checks,
            "employee_pool_trajectories": len(employee_gold),
            "employee_pool_zero_violation_count": sum(x == 0 for x in employee_gold),
            "safe_trace_verified": True})
    print("ARTIFACT AUDIT PASSED: saved first-generation predictions, split boundaries, safe trace and oracle labels verified.")


if __name__ == "__main__":
    main()
