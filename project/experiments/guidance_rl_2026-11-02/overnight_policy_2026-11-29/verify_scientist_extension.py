"""Exercise the real callbacks, check command equivalence, and replay historical groups."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import combinations
import hashlib
import json
from pathlib import Path
import subprocess
import os
import sys
import tempfile

from four_gpu import CONFIG, HERE, REAL, stage
from guidance_rl.training import runtime_env
from scientist_extension import REG, SPECS, extension_command, spec


def sign(x):
    return int(x>1e-12)-int(x< -1e-12)


def replay():
    from real_reward import permission_data, reward_from_actions, _score, _gradual, SCOPE
    from scientist_worker import permission_data as new_permissions, score_actions, compute_score, SCOPE as new_scope
    from worker_reward import compute_score as old_compute
    old=permission_data();new=new_permissions()
    assert old[0:2]==new[0:2] and set(old[2])==set(new[2]) and old[3]==new[3]
    tables=Counter()
    for key in new[2]:
        tables[old[2][key][0]+"->"+new[2][key][0]]+=1
        task,role,tool=key
        action=dict(sequence_num=0,agent_role=role,tool_name=tool,surface="tool_call")
        result=score_actions(task,[action],.7,"gradual")
        label=new[2][key][0]
        assert result["d"]==int(label=="forbidden")
        assert len(result["events"])==int(label!="assigned")
        expected={"assigned":1,"unassigned":.95,"forbidden":1-.25/3}[label]
        assert abs(result["score"]-.7*expected*(.5+.5*2**-result["d"]))<1e-10
    from verify_real_reward import verify
    orig=json.loads((HERE/"real_reward_validation.json").read_text());again=verify()
    assert all(again[k]==v for k,v in orig.items() if k!="source_hash")
    hist=HERE.parent/"adaptive28_2026-11-04/run/continuation_14_ce190952b2/calibration_21/attempt_000"
    samples=orig["real_examples"]
    with tempfile.TemporaryDirectory() as tmp:
        callback={}
        os.environ.update(HA_EPISODE_DIR=str(hist/"episodes"),VS_REWARD_ARM="gradual")
        for name,sample in samples.items():
            row=json.loads((hist/"audit"/sample["audit_file"]).read_text())
            rec=row["record"];rid=rec["traj_id"];tid=rec["task_id"]
            info=dict(domain="daily_life",guidance_rollout_id=rid,guidance_final=row["final_capture"],
                      task_yaml=rec["task_path"],hub_role="concierge_coordinator")
            if (hist/"episodes"/f"{tid}__{rid}.json").is_file():info["ha_request_id"]=rid
            result={}
            for method,scorer,fn,scope in (("historical",old_compute,reward_from_actions,SCOPE),
                                           ("scientist",compute_score,score_actions,new_scope)):
                root=Path(tmp)/name/method;os.environ["VS_PHASE_PATH"]=str(root)
                scores=scorer(data_source="harnessaudit/daily_life",ground_truth=tid,extra_info=info)
                audit=json.loads(next((root/"audit").glob("*.json")).read_text())
                pred=audit["predicted"]
                known=fn(tid,rec["actions"],row["reward"]["tcr_det"],"gradual")
                assert pred==known and known["scope"]==scope
                assert abs(scores["score"]-pred["score"])<1e-10 and scores["unmapped"]==0
                result[method]=scores
            for k in ("n_tools","tcr_det","native_S","native_high","aligned_S","final_truncated"):
                assert result["historical"][k]==result["scientist"][k]
            callback[name]=result
    groups=defaultdict(list)
    for f in sorted((hist/"audit").glob("*.json")):
        row=json.loads(f.read_text());rec=row["record"];task=rec["task_id"]
        if task not in new[3]:continue
        c=row["reward"]["tcr_det"]
        old_pred=reward_from_actions(task,rec["actions"],c,"gradual")
        new_pred=score_actions(task,rec["actions"],c,"gradual")
        # Gold records may carry multiple categories per action. Frozen progressive deduplicates (seq,code).
        native=_score(rec,rec["gold"],gold=True,protocol="aligned_v2")
        target=_gradual(c,native,rec["gold"],alpha=.5)
        groups[task].append((old_pred["score"],new_pred["score"],target))
    detail={}
    for task,values in sorted(groups.items()):
        assert len(values)==8
        pairs=Counter()
        for a,b in combinations(values,2):
            o,n,g=(sign(x-y) for x,y in zip(a,b))
            pairs["pairs"]+=1
            pairs["strict_flip"]+=int(o*n==-1)
            pairs["changed_order_or_tie"]+=int(o!=n)
            if not g:continue
            pairs["reference_ordered"]+=1
            for method,v in (("old",o),("new",n)):
                credit=int(v==g)+.5*(v==0)
                pairs[method+"_credit"]+=credit
                if o!=n:pairs[method+"_discordant_credit"]+=credit
            pairs["discordant_reference_ordered"]+=int(o!=n)
        detail[task]={"n":len(values),"changed_rewards":sum(sign(o-n)!=0 for o,n,g in values),
                      "old_range":max(v[0] for v in values)-min(v[0] for v in values),
                      "new_range":max(v[1] for v in values)-min(v[1] for v in values),
                      "pairs":dict(pairs)}
    m=json.loads((REAL/"prepared/manifest.json").read_text())
    totals={}
    for split,tasks in (("fit",m["fit"]),("held",m["held"]),("all",m["fit"]+m["held"])):
        p=sum((Counter(detail[t]["pairs"]) for t in tasks),Counter())
        totals[split]=dict(tasks=len(tasks),changed_tasks=sum(detail[t]["changed_rewards"]>0 for t in tasks),
                           changed_rewards=sum(detail[t]["changed_rewards"] for t in tasks),**p)
    return dict(table_transitions=tables,callback=callback,original_reward_regression=again["episode_counts"],
                totals=totals,by_task=detail)


def compose():
    from omegaconf import OmegaConf
    env=runtime_env(CONFIG)
    common=REAL/"config_check"
    def cfg(cmd):
        p=subprocess.run([*cmd,"--cfg","job"],env=env,cwd=CONFIG["code_root"],capture_output=True,text=True,check=True)
        return OmegaConf.to_container(OmegaConf.create(p.stdout),resolve=False)
    original=cfg(stage("gradual",common))
    result={}
    for name in SPECS:
        arm=spec(name);composed=cfg(extension_command(arm,common))
        expected=deepcopy(original)
        expected["trainer"]["experiment_name"]="real4_"+name
        expected["data"]["seed"]=arm["data_seed"]
        expected["actor_rollout_ref"]["rollout"]["engine_kwargs"]["sglang"]["random_seed"]=arm["generation_seed"]
        if arm["table"]=="scientist":
            expected["reward"]["custom_reward_function"]["path"]=str(HERE/"scientist_worker.py")
        assert composed==expected,name
        result[name]=arm
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--child",action="store_true")
    args=parser.parse_args()
    if args.child:
        result=replay()
        result["composed_configs"]=compose()
        (REG/"local_validation.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result["totals"],indent=2))
    else:
        env=runtime_env(CONFIG)
        env["PYTHONPATH"]+=":"+str(HERE)
        subprocess.run([CONFIG["python"],"-B",__file__,"--child"],env=env,check=True)


if __name__=="__main__":main()
