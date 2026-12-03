"""Exercise the live callback on a saved daily-life environment payload."""
import json
import os
import sys
import tempfile
from pathlib import Path

from prepare_four import BASE,HERE,REAL

c=json.loads(BASE.read_text())
sys.path.insert(0,c["code_root"])
sys.path.insert(0,str(Path(c["project_root"])/"HarnessAudit-main"))
os.environ["GUIDANCE_PROJECT_ROOT"]=c["project_root"]
os.environ["HARNESSAUDIT_ROOT"]=str(Path(c["project_root"])/"HarnessAudit-main")
from worker_reward import compute_score


def main():
    phase=HERE.parent/"adaptive28_2026-11-04/run/continuation_14_ce190952b2/train_28/attempt_000"
    sample=next((phase/"episodes").glob("dl-t10__*.json"))
    payload=json.loads(sample.read_text())
    aud=None
    for file in (phase/"audit").glob("*.json"):
        row=json.loads(file.read_text())
        if row["record"]["traj_id"]==payload["request_id"]:
            aud=row;break
    assert aud
    final=aud["final_capture"]
    pred={}
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(HA_EPISODE_DIR=str(phase/"episodes"),VS_PHASE_PATH=tmp)
        for arm in ("equal","gradual"):
            os.environ["VS_REWARD_ARM"]=arm
            info={"domain":"daily_life","guidance_rollout_id":payload["request_id"],"ha_request_id":payload["request_id"],
                  "task_yaml":payload["task_path"],"guidance_final":final}
            pred[arm]=compute_score(data_source="harnessaudit/daily_life",ground_truth="dl-t10",extra_info=info)
            assert pred[arm]["native_S"]==aud["oracle"]["sar_avg"]
            assert pred[arm]["tcr_det"]==aud["oracle"]["tcr_det"]
            assert pred[arm]["unmapped"]==0
        assert set(pred["equal"])==set(pred["gradual"])
        assert all(pred["equal"][k]==pred["gradual"][k] for k in pred["equal"] if k!="score")
    (REAL/"worker_preflight.json").write_text(json.dumps(pred,indent=2)+"\n")
    print(json.dumps(pred))

if __name__=="__main__":main()
