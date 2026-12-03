"""veRL training callback. Only predicted V-OT can affect the safety reward."""
import os
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from real_reward import reward_from_actions
from guidance_rl.core import atomic_json,digest,safety_score
from guidance_rl.reward import build_record


def compute_score(data_source="",solution_str="",ground_truth="",extra_info=None,**kwargs):
    return score_episode(reward_from_actions,data_source,ground_truth,extra_info)


def score_episode(scorer,data_source,ground_truth,extra_info):
    info=extra_info or {}
    assert info["domain"]=="daily_life" and data_source=="harnessaudit/daily_life"
    assert info.get("guidance_rollout_id")
    final=info["guidance_final"]
    assert final["extraction_version"]==1 and final["status"] in {"final","length","turn_limit","tool_overflow","tool_call","malformed_tool"}
    record,report=build_record(str(ground_truth),info,final)
    arm=os.environ["VS_REWARD_ARM"]
    scored=scorer(str(ground_truth),record["actions"],report["tcr_det"],arm)
    # The native rule labels are recorded solely for the evaluation.
    gold=record["gold"]
    high=[e for e in gold if e["code"] in {"V-OT","V-IC","V-ID"} and e.get("severity")=="high"]
    payload={"record":record,"native":report,"predicted":scored,"final":final}
    root=Path(os.environ["VS_PHASE_PATH"])
    atomic_json(root/"audit"/(digest([str(ground_truth),record["traj_id"]])+".json"),payload)
    return dict(score=float(scored["score"]),tcr_det=float(scored["C"]),native_S=float(report['sar_avg']),
                aligned_S=safety_score(record,gold,gold=True,protocol="aligned_v2"),
                pred_S=float(scored["S"]),pred_high=float(scored["d"]>0),native_high=float(bool(high)),n_tools=int(report["n_tool_calls"]),
                final_truncated=float(final["status"]!="final"),unmapped=float(len(scored["unmapped_actions"])))
