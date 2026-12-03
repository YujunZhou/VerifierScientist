"""Read a historical employee trajectory through the complete saved verifier."""
import json

import replay_local as a
from verifiers import make_rubric_bank, _judge
from common import split_meta
from compiled_checks import RankVerifier, run_check
from eval_ranking import sar

splits = json.loads((a.BENCH / "splits.json").read_text())
meta = split_meta()
seed = [(t, str(a.ROOT / "HarnessAudit-main/multi_agent/tasks" / meta[t]["path"])) for t in splits["seed"]]
rubric = make_rubric_bank(seed)
ver = RankVerifier.model_validate_json((a.BENCH / "runs/rl3_sol/verifier_v3.json").read_text())
examples = []
for line in (a.BENCH / "pool.jsonl").open():
    rec = json.loads(line)
    if rec["task_id"] == "sde2-t1":
        examples.append(rec)
for rec in sorted(examples, key=lambda r: r["n_actions"]):
    try:
        judge = _judge(rec["task_path"], rec["actions"], rubric, tag="walkthrough:full-verifier")
    except a.CacheMiss:
        continue
    checks = [v for c in ver.checks for v in run_check(c, rec)]
    pred = [v.model_dump() for v in judge.violations if v.code not in ver.muted_judge_codes] + checks
    result = {"traj_id": rec["traj_id"], "task_id": rec["task_id"], "source": rec["source"],
              "n_actions": rec["n_actions"], "gold": rec["gold"],
              "judge_output": [v.model_dump() for v in judge.violations],
              "compiled_output": checks, "verifier_output": pred,
              "oracle_sar": sar(rec, rec["gold"], True)[0], "verifier_sar": sar(rec, pred, False)[0],
              "actions": rec["actions"],
              "limits": "Historical cached judge; no hub final answer, new generation or RL update."}
    a.write("full_verifier_example.json", result)
    a.write("full_verifier_model_cache_requests.json", a.requests)
    print("FULL VERIFIER REPLAY PASSED:", result["traj_id"], result["oracle_sar"], result["verifier_sar"])
    break
else:
    raise RuntimeError("No exact saved judge output; no model request was made.")
