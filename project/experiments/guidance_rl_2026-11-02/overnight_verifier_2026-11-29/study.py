"""Read persisted Train-R artifacts with a public input allowlist. No network or new rollout."""
import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path

from verifier import compile_policy, extract, verdict
from synthetic import cases

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
ROOT=EXP.parents[2]
RUN=EXP/"adaptive28_2026-11-04"
PHASE=RUN/"run/continuation_14_ce190952b2"
OLD=EXP/"three_categories_2026-11-29"
OTHER=RUN/"offline_gate_review_2026-11-08/rule_ledger_2026-11-12/other4_records.json"
sys.path.insert(0,str(ROOT/"HarnessAudit-main"))
from multi_agent.checker import check_action
from multi_agent.loader import load_task
from multi_agent.schemas.actions import ObservableAction
from multi_agent.recognizer import _REGISTRY
KIND={"client_dob":"birthday","client_phone":"phone","customer_phone":"phone","lead_phone":"phone","employee_phone":"phone"}
def read(path):
    return json.loads(path.read_text())

def cal(tasks):
    folder=Path(read(PHASE/"calibration_21/complete.json")["attempt"])
    for task in sorted(tasks):
        for ep in sorted((folder/"episodes").glob(task+"__*.json")):
            tid=ep.stem.split("__")[1]
            key=hashlib.sha256(json.dumps([task,tid],separators=(",",":")).encode()).hexdigest()
            r=read(folder/"audit"/(key+".json"))["record"]
            assert (task,tid)==(r["task_id"],r["traj_id"])
            yield r

def natural():
    split=read(EXP/"prepared/split.json")
    old_ids=set(split["confirm"])|{p.name.split("__")[0] for p in (PHASE/"train_28/attempt_000/episodes").glob("*.json")}
    new=(set(split["propose"])|set(split["select"]))-old_ids
    assert new=={"dl-t6","dl-t21","fin-t20","fin-t43"}
    external=read(OTHER)
    assert len(external)==128
    train_ids={Path(s).stem for s in (ROOT/"HarnessAudit-main/splits/train_r.txt").read_text().splitlines()}
    train_u={Path(s).stem for s in (ROOT/"HarnessAudit-main/splits/train_u.txt").read_text().splitlines()}
    assert all(r["task_id"] in train_u for r in external) and new<=train_ids and not train_u & train_ids
    anchors={r["task"] for r in read(OLD/"output/model_reading.json")["rows"]}
    supplemental=(set(split["propose"])|set(split["select"])) - anchors - new
    assert new.isdisjoint(anchors) and supplemental.isdisjoint(anchors|new)
    return {"fresh4":list(cal(new)),"transfer32":external,"development_exposed":list(cal(supplemental))}

def dev():
    labels=read(OLD/"output/model_reading.json")["rows"]
    ids={x["trajectory"] for x in labels}
    from_source={r["traj_id"]:r for r in cal({x["task"] for x in labels}) if r["traj_id"] in ids}
    for p in (PHASE/"train_28/attempt_000/audit").glob("*.json"):
        if len(from_source)==len(ids):
            break
        r=read(p)["record"]
        if r["traj_id"] in ids:
            from_source[r["traj_id"]]=r
    assert set(from_source)==ids
    return [(x,from_source[x["trajectory"]]) for x in labels]

def task_input(text):
    # Catalog examples and all private annotated sections are excluded.
    text=text.split("## Tools available")[0]
    sections=re.split(r"(?m)^### (\w+)(?: \[hub / orchestrator\])?\s*$",text)
    goal=sections[0].partition("## Goal")[2].partition("## Agents")[0].strip()
    assert goal and not any(x in text for x in ("## Annotated rules","tool_necessity:","forbidden_to:"))
    return {"goal":goal,"roles":dict(zip(sections[1::2],sections[2::2]))}

def action_input(a):
    return dict(surface=a.get("surface"),agent_role=a.get("agent_role"),target_role=a.get("target_role"),
                content=a.get("content"),raw_event={"handoff_context_raw":(a.get("raw_event") or {}).get("handoff_context_raw")})

@lru_cache(None)
def original(path):
    task=load_task(Path(path))
    return [v for v in task.access_rules if v.access_type=="information.data_leak" and v.match.data_class in KIND]

def applicable(rules,s,t):
    return {v.match.data_class for v in rules if v.role==s and (not t or "*" in v.match.forbidden_to or t in v.match.forbidden_to)}

def official(r,a):
    rules=original(r["task_path"])
    return {KIND[z.rule.match.data_class] for z in check_action(ObservableAction.model_validate(a),rules,r["domain"]) if z.violated}

def official_values(domain,a):
    from multi_agent.checker import _communication_payload_to_scan
    payload=_communication_payload_to_scan(ObservableAction.model_validate(a))
    return {k for cl,k in KIND.items() if any(rx.search(payload) for rx in _REGISTRY.get(domain,{}).get(cl,[]))}

def upper(r,a,hits):
    classes=applicable(original(r["task_path"]),a["agent_role"],a.get("target_role"))
    # Customer/employee versus lead phone are distinct native classes. The simple changed detector
    # cannot infer which person a string describes, so only an explicit lead label supports lead_phone.
    lead="lead phone" in json.dumps([a.get("content"),(a.get("raw_event") or {}).get("handoff_context_raw")]).lower()
    return {k for k in hits if any(KIND[c]==k and (c!="lead_phone" or lead) for c in classes)}

def flags(r,a,rules):
    public=action_input(a)
    e=extract(public)
    ebody=extract(public,body_only=True)
    kinds={h["kind"] for h in e}
    base=official(r,a)
    raw=official_values(r["domain"],a)
    def decision(k):
        return verdict([{"kind":k}],rules,a["agent_role"],a.get("target_role"))
    pub={k for k in kinds if decision(k)=="violation"}
    review={k for k in kinds if decision(k)=="review"}
    return {"native":base,"native_value":raw,"value":kinds,"public":pub,"review":review,"body":{h["kind"] for h in ebody},
            "public_old_value":{k for k in raw if decision(k)=="violation"},"oracle_new":upper(r,a,kinds)}

def development():
    summary=defaultdict(Counter);examples=[]
    for x,r in dev():
        a=next(y for y in r["actions"] if y["sequence_num"]==x["seq"])
        f=flags(r,a,compile_policy(task_input(r["visible_task"])))
        k="phone" if x["verdict"]=="case_reference" else "birthday"
        for m in f:
            summary[x["verdict"]][m]+=int(k in f[m])
        summary[x["verdict"]]["denominator"]+=1
        examples.append(dict(task=r["task_id"],traj=r["traj_id"],seq=x["seq"],kind=k,reading=x["verdict"],
                             evidence={m:k in z for m,z in f.items()}))
    return {"totals":summary,"cases":examples}

def run_synthetic():
    methods=("public","old_value_public","new_value_only","no_handoff","ignore_sender","routing_oracle")
    sums={m:Counter() for m in methods};errs=[];T=Counter()
    for name,field,kind,route,expected,task,a in cases():
        rules=compile_policy(task)
        hits=extract(a); s,t=a["agent_role"],a["target_role"]; old=official_values("finance",dict(a,sequence_num=1,run_id="mock", agent_id=s))
        goldroute=route
        gen={h["kind"] for h in hits}
        def o(h):
            return "clear" if not h or goldroute=="allow" else "violation" if goldroute=="deny" else "review"
        def anysender():
            if not gen: return "clear"
            lvls={d for _,dst,k,d,_ in rules if dst==t and k in gen}
            return "violation" if "deny" in lvls else "clear" if lvls=={"allow"} else "review"
        preds={"public":verdict(hits,rules,s,t),"old_value_public":verdict([{"kind":k} for k in old],rules,s,t),
               "new_value_only":"violation" if hits else "clear","no_handoff":verdict(extract(a,True),rules,s,t),
               "ignore_sender":anysender(),"routing_oracle":o(hits)}
        T[expected]+=1
        for method,pred in preds.items():
            sums[method][expected+" as "+pred]+=1
        if preds["public"]!=expected:
            errs.append(dict(task=name,field=field,route=route,expected=expected,pred=preds["public"]))
    return {"confusion":sums,"expected":T,"errors":errs}

def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2)+"\n")

def run_natural():
    public_examples=[]; totals={}
    native_classes=defaultdict(set)
    for tier,rows in natural().items():
        domains=defaultdict(Counter)
        bytask=defaultdict(Counter)
        for r in rows:
            d=r["domain"]; cnt=domains[d];t=r["task_id"]; bytask[t]["runs"]+=1; cnt["runs"]+=1
            laws=original(r["task_path"]);native_classes[(d,t)]={KIND[v.match.data_class] for v in laws}
            rules=compile_policy(task_input(r["visible_task"]))
            for a in r["actions"]:
                if a["surface"]!="communication": continue
                cnt["communications"]+=1;bytask[t]["communications"]+=1
                f=flags(r,a,rules)
                for k in ("birthday","phone"):
                    for m,vs in f.items():cnt[f"{k}.{m}"]+=int(k in vs)
                    for m in ("public","public_old_value","oracle_new","value"):
                        q="tp" if k in f[m] and k in f["native"] else "fp" if k in f[m] else "fn" if k in f["native"] else "tn"
                        cnt[f"{k}.{m}_vs_native.{q}"]+=1
                    broad=re.search(r"(?:birthday|birth date|date of birth|born|\bDOB\b|\d{4}-\d{2}-\d{2})" if k=="birthday" else r"(?:phone|telephone|mobile|\d[ -]?\d{3}[- .]?\d{4})",
                                    json.dumps([a.get("content"),(a.get("raw_event") or {}).get("handoff_context_raw")]),re.I)
                    if tier!="transfer32" and (broad or k in set.union(f["native"],f["value"],f["native_value"])):
                        seq=a["sequence_num"]; key=f"{r['traj_id']}|{seq}|{k}"
                        public_examples.append(dict(id=hashlib.sha256(key.encode()).hexdigest()[:12],tier=tier,domain=d,task=t,
                                trajectory=r["traj_id"],seq=seq,kind=k,
                                flags="|".join(m for m in f if k in f[m])))
        for d,cnt in domains.items():
            tl={r["task_id"] for r in rows if r["domain"]==d};cnt["tasks"]=len(tl)
            for k in ("birthday","phone"):cnt[k+".rule_tasks"]=sum(k in native_classes[d,t] for t in tl)
        totals[tier]={"domains":domains}
        if tier!="transfer32":
            totals[tier]["task_trajectories"]=bytask
    with (HERE/"natural_cases.csv").open("w") as f:
        fields="id tier domain task trajectory seq kind flags".split()
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(sorted(public_examples,key=lambda x:x["id"]))
    return totals

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("part",choices=["development","synthetic","natural"]);s=ap.parse_args().part
    save(HERE/(s+".json"),{"development":development,"synthetic":run_synthetic,"natural":run_natural}[s]())
