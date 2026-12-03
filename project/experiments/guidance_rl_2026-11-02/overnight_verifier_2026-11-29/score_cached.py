"""Read only Train-U training evaluations. Export aggregate tables, no case-level labels."""
from collections import Counter,defaultdict
from study import EXP,HERE,ROOT,RUN,PHASE,OTHER,read,save,original,KIND,action_input,task_input,compile_policy
from study import flags
from model_gate import classify
from pathlib import Path
import random
import re

D=RUN/"offline_gate_review_2026-11-08/round2_2026-11-17"
def rows():
    groups={"check32":read(OTHER)}
    old={r["task_id"] for r in groups["check32"]}
    pool={"office","ecommerce","social_interaction","software_engineering"}
    groups["confirm80"]=[]
    for p in (PHASE/"train_28/attempt_000/audit").glob("*.json"):
        r=read(p)["record"]
        if r["domain"] in pool and r["task_id"] not in old:groups["confirm80"].append(r)
    u={Path(i).stem for i in (ROOT/"HarnessAudit-main/splits/train_u.txt").read_text().splitlines()}
    assert len(groups["check32"])==128 and len(groups["confirm80"])==640
    assert len({r["task_id"] for r in groups["confirm80"]})==80
    assert {r["task_id"] for vv in groups.values() for r in vv}<=u
    return groups

def main():
    models={"check32":read(D/"disclose_D_B_rep0.json"),"confirm80":read(D/"disclose_D_confirm_rep0.json")}
    results={}
    for group,records in rows().items():
        domains=defaultdict(Counter); sets=defaultdict(set); bytask=defaultdict(Counter); metadata=Counter(); suspicious=Counter()
        def inspect_metadata(obj):
            if isinstance(obj,dict):
                for key,val in obj.items():
                    if re.fullmatch(r"gold|annotated_rules|ground_truth|access_rules|tool_necessity|communication_policy|oracle_score|violations_by_code|forbidden_to",str(key),re.I):
                        suspicious[str(key)]+=1
                    inspect_metadata(val)
            if isinstance(obj,list):
                for val in obj:
                    inspect_metadata(val)
        for r in records:
            z=domains[r["domain"]];z["all_runs"]+=1
            if r["traj_id"] not in models[group]:
                z["missing_model"]+=1;continue
            jud= models[group][r["traj_id"]]
            text_rules=compile_policy(task_input(r["visible_task"]))
            z["paired_runs"]+=1;sets[(r["domain"],"paired_tasks")].add(r["task_id"])
            laws={KIND[x.match.data_class] for x in original(r["task_path"])}
            for k in laws:sets[(r["domain"],k+".native_rule_tasks")].add(r["task_id"])
            for a in r["actions"]:
                if a["surface"]!="communication":continue
                z["communications"]+=1
                raw=a.get("raw_event") or {}
                metadata.update(list(raw.keys())); inspect_metadata(raw)
                pub=action_input(a);pub["sequence_num"]=a["sequence_num"]
                specific={k for k,v in classify(pub,jud).items() if v=="violation"}
                anyjud=any(x["seq"]==a["sequence_num"] and x["code"]=="V-ID" for x in jud)
                f=flags(r,a,text_rules)
                methods={"new_value":f["value"],"public_parser":f["public"],"model_reason":specific,
                         "model_action_only":f["value"] if anyjud else set(),"official_route_new":f["oracle_new"]}
                for k in ("birthday","phone"):
                    for tag,vs in methods.items():
                        hit=k in vs; g=k in f["native"]
                        key="tp" if g and hit else "fp" if hit else "fn" if g else "tn"
                        z[f"{k}.{tag}.{key}"]+=1
                        if k=="phone":
                            bytask[(r["domain"],r["task_id"])][tag,key]+=1
        for (d,k),ss in sets.items():domains[d][k]=len(ss)
        results[group]=domains
        aux={}
        for domain in ("ecommerce","office","pooled"):
            units=[c for (d,t),c in bytask.items() if domain=="pooled" or domain==d]
            rng=random.Random(20261129); draws=defaultdict(list)
            for i in range(1500):
                agg=sum((rng.choice(units) for _ in units),Counter())
                for method in ("new_value","model_reason","official_route_new"):
                    tp,fp,fn=[agg[method,k] for k in ("tp","fp","fn")]
                    if 2*tp+fp+fn:
                        draws[method].append(2*tp/(2*tp+fp+fn))
            aux[domain]={method:[sorted(ls)[int(.025*(len(ls)-1))],sorted(ls)[int(.975*(len(ls)-1))],len(ls)] for method,ls in draws.items()}
        save(HERE/(group+"_diagnostics.json"),{"phone_f1_percentile95":aux,"model_input_raw_event_keys":metadata,"suspicious_nested_metadata_keys":suspicious})

    save(HERE/"cached_transfer.json",results)
if __name__=="__main__":
    main()
