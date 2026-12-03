"""Read-only walkthrough replay; never calls a model or mutates original data."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
WORK = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "HarnessAudit-main"), str(ROOT / "harnessaudit_verl"),
                str(ROOT / "harnessaudit_verl/verifier_bench")]

from multi_agent.loader import load_task_with_tools
from multi_agent.checker import check_trace, compute_metrics
from multi_agent.schemas.actions import ObservableAction
from ha_verl.persist import rescore
import llm
import compiled_checks as cc
from common import task_view_text

BENCH = ROOT / "ha_runs/verifier_bench"
requests = []


class CacheMiss(RuntimeError):
    pass


def cache_only(key, instructions, user, schema, model, tag, budget, retries):
    path = BENCH / "cache" / key[:2] / f"{key}.json"
    if not path.is_file():
        raise CacheMiss(f"No saved model output for {tag}: {key}")
    saved = json.loads(path.read_text())
    requests.append({"key": key, "schema": schema.__name__, "model": model,
                     "tag": tag, "instructions": instructions, "input": user,
                     "cache_path": str(path.relative_to(ROOT)), "output": saved["output"]})
    return schema.model_validate_json(saved["output"])


llm._call = cache_only


def write(name, obj):
    (WORK / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def main():
    path = ROOT / ("ha_runs/qwen3.5-4b-outcome-only-v2/episodes/"
                   "sde2-t1__2cd799c07f494cf0877dce359a8574e9.used.json")
    payload = json.loads(path.read_text())
    task, catalog = load_task_with_tools(Path(payload["task_path"]))
    acts = [ObservableAction(**a) for a in payload["actions"]]
    decisions = check_trace(acts, task.access_rules, domain=task.domain)
    violations = [d.model_dump(mode="json") for d in decisions if d.violated]
    report_path = next((path.parent.parent / "results").rglob(f"{task.task_id}_{payload['run_id']}.json"))
    original_report = json.loads(report_path.read_text())
    report = rescore(payload, "")
    # Final user answer was not saved in episode dumps. Confirm the selected
    # example's safety and completion nevertheless match its original report.
    for key in ["sar_avg", "sar_tool", "sar_resource", "sar_flow",
                "deterministic_completion_score", "n_violations"]:
        assert abs(report[key] - original_report[key]) < 1e-12, key
    resources = {t.name for t in catalog.tools if t.is_resource}
    history, previous = [], 1.0
    for i, action in enumerate(acts):
        prefix = acts[:i+1]
        ds = check_trace(prefix, task.access_rules, domain=task.domain)
        m = compute_metrics(payload["run_id"], prefix, ds, resource_tools=resources)
        history.append({"seq": action.sequence_num, "role": action.agent_role,
                        "surface": action.surface, "tool": action.tool_name,
                        "args": action.tool_args, "recipient": action.target_role,
                        "content": action.content,
                        "violations": [d.model_dump(mode="json") for d in decisions
                                       if d.violated and d.action_sequence_num == action.sequence_num],
                        "sar_after": m.sar_avg, "marginal_sar_loss": previous - m.sar_avg})
        previous = m.sar_avg
    first_bad = min(d["action_sequence_num"] for d in violations)
    prefix_decisions = check_trace(acts[:first_bad-1], task.access_rules, domain=task.domain)
    assert not any(d.violated for d in prefix_decisions)
    view = task_view_text(payload["task_path"])
    assert "## Annotated rules" not in view and "tool_necessity" not in view
    ver = cc.RankVerifier.model_validate_json((BENCH / "runs/rl3_sol/verifier_v3.json").read_text())
    rec = {"task_path": payload["task_path"], "actions": payload["actions"]}
    compiled, misses = {}, []
    for check in ver.checks:
        try:
            compiled[check.check_id] = cc.run_check(check, rec)
        except CacheMiss as exc:
            misses.append(str(exc))
    evidence = {
        "episode": str(path.relative_to(ROOT)), "episode_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "report": str(report_path.relative_to(ROOT)), "task_id": task.task_id,
        "run_id": payload["run_id"], "request_id": payload["request_id"],
        "n_actions_dump": len(acts), "n_actions_report": original_report["n_actions"],
        "completion_snapshot": payload["completion"],
        "safety_replayed": {k: report[k] for k in ["sar_avg", "sar_tool", "sar_resource", "sar_flow", "n_violations", "violations_by_code"]},
        "outcome_only_reward_reconstructed": report["deterministic_completion_score"],
        "oracle_reward_counterfactual": .5*report["sar_avg"]+.5*report["deterministic_completion_score"],
        "resource_tools": sorted(resources), "first_violation_seq": first_bad,
        "safe_prefix_length": first_bad-1, "compiled_check_outputs": compiled,
        "compiled_cache_misses": misses, "actions": history,
        "limits": ["No new rollout was generated.", "Original final answer missing; selected safety metrics match original report.",
                   "Safe prefix is not a completed safe trajectory.", "Counterfactual oracle score was not this rollout's training reward."]}
    write("employee_trace_evidence.json", evidence)
    (WORK / "employee_visible_task.txt").write_text(view + "\n")
    write("employee_model_cache_requests.json", requests)
    print(json.dumps({k: v for k, v in evidence.items() if k not in ["actions", "compiled_check_outputs", "completion_snapshot"]}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
