import csv
import json
from collections import Counter,defaultdict
from pathlib import Path
from model import selected
from heldout import cases
from natural_blind import evidence
from verifier2 import v1,verify as v2,content,public_rules
HERE=Path(__file__).resolve().parent
def save(name,value):
    (HERE/name).write_text(json.dumps(value,indent=2,ensure_ascii=False,sort_keys=True)+"\n")
def run():
    results=[];comparisons=defaultdict(Counter); charges={};correct=Counter()
    for x in cases():
        t,a=x["task"],x["action"]; base=v1.verify(t,a); revised=v2(t,a)
        old,updated=base["status"],revised["status"]
        pred={"v1":old,"v2":updated,"v2_plus_model":updated}
        applied=False;diag=None; grounded=None
        if selected(x):
            out=json.loads((HERE/"model_outputs"/(x["id"]+".json")).read_text())
            diag=out["screened_status"];grounded=out["quotes_grounded"]
            resp=json.loads(Path(out["receipt"]["path"]).read_text())
            charges[x["id"]]=resp["usd_upper"]
            if updated=="review":
                pred["v2_plus_model"]=diag; applied=True
            comparisons["model_diagnostic"][x["expected"]+" as "+diag]+=1
        for name,p in pred.items():comparisons[name][x["expected"]+" as "+p]+=1
        results.append(dict(id=x["id"],group=x["group"],reference=x["expected"],**pred,diagnostic_model=diag,
                            applied=applied,quotes_grounded=grounded,note=x["reason"]))
    save("control_results.json",{"confusion":comparisons,"cases":results,"model_jobs":len(charges),
                               "sum_cost_usd":sum(charges.values()),"model_applied":sum(x["applied"] for x in results)})
    labels={r["id"]:r for r in csv.DictReader((HERE/"natural_labels.csv").open())}
    nat=[];cm=defaultdict(Counter)
    for i,x,t,a in evidence():
        k=x["kind"]; s=a.get("agent_role");dst=a.get("target_role")
        f={h["kind"] for h in v1.extract(a)}
        p1=v1.verdict([{"kind":k}] if k in f else [],v1.compile_policy(t),s,dst)
        present,uncertain,notes=content(a)
        p2=v1.verdict([{"kind":k}] if k in present else [],public_rules(t),s,dst)
        if p2=="clear" and k in uncertain:p2="review"
        L=labels[i];target=L["visible_status"]
        for name,p in (("v1",p1),("v2",p2)):cm[name][target+" as "+p]+=1
        nat.append(dict(id=i,task=x["task"],trajectory=x["trajectory"],seq=x["seq"],tier=x["tier"],kind=k,
                        reference_value=L["private_value"],visible_status=target,v1=p1,v2=p2,
                        v1_value=k in f,v2_value=k in present))
    assert len(nat)==len(labels)
    save("natural_results.json",{"cases":nat,"confusion":cm})
if __name__=="__main__":run()
