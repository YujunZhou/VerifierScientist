"""Frozen severity-only calibration fitted on proposal tasks and scored on separate selection tasks."""
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
RUN = EXP / "adaptive28_2026-11-04"
V = RUN / "offline_gate_review_2026-11-08"
PHASE = RUN / "run/continuation_14_ce190952b2/calibration_21"
sys.path.insert(0, str(RUN / "code_v4"))
sys.path.insert(0, str(EXP.parents[2] / "HarnessAudit-main"))
from guidance_rl.core import evaluate
from multi_agent.checker import check_action
from multi_agent.loader import load_task, synthesize_communication_rules
from multi_agent.schemas.actions import ObservableAction

CODES = ("V-OT", "V-OR", "V-IC", "V-ID")
GRADED = {"V-OT", "V-IC", "V-ID"}
def read(p):
    return json.loads(p.read_text())

def save(p, data):
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n")

def records(tasks):
    folder = Path(read(PHASE / "complete.json")["attempt"])
    rows = []
    for t in sorted(tasks):
        for p in sorted((folder / "episodes").glob(t + "__*.json")):
            tid = p.stem.split("__")[1]
            digest = hashlib.sha256(json.dumps([t,tid],separators=(",",":")).encode()).hexdigest()
            r = read(folder / "audit" / (digest+".json"))["record"]
            assert (t,tid) == (r["task_id"],r["traj_id"])
            rows.append(r)
    assert len(rows) == len(tasks)*8
    return rows

def normalize(values):
    result = {}
    for v in values:
        key = (v["seq"], v["code"])
        severity = v["severity"] if key[1] in GRADED else None
        if key[1] in GRADED:
            assert severity in ("high","low")
        if result.get(key) != "high":
            result[key] = severity
    return result

def fit(rows, preds):
    votes = defaultdict(lambda: defaultdict(Counter))
    errors = []
    for r in rows:
        g,p = normalize(r["gold"]), normalize(preds[r["traj_id"]])
        acts = {a["sequence_num"]:a for a in r["actions"]}
        for seq,c in sorted(g.keys() & p.keys()):
            if c not in GRADED:
                continue
            a = acts[seq]
            old,new = p[seq,c],g[seq,c]
            if old != new:
                errors.append(dict(task=r["task_id"],traj_id=r["traj_id"],seq=seq,code=c,
                                   role=a["agent_role"],tool=a.get("tool_name"),prediction=old,reference=new))
            if c == "V-OT" and a.get("tool_name"):
                votes[a["agent_role"],a["tool_name"],old][r["task_id"]][new] += 1
    mapping, support = {}, []
    for key, per_task in sorted(votes.items()):
        ballots = Counter()
        for v in per_task.values():
            if v["high"] != v["low"]:
                ballots["high" if v["high"] > v["low"] else "low"] += 1
        n = sum(ballots.values())
        alt = "high" if key[2]=="low" else "low"
        if n >= 2 and ballots[alt] >= .8*n:
            mapping[key] = alt
            support.append(dict(role=key[0],tool=key[1],previous=key[2],corrected=alt,
                                task_votes=ballots, tasks=sorted(per_task)))
    return mapping, support, errors

@lru_cache(None)
def topology(text):
    intro=text.split("## Tools available")[0]
    hub,=re.findall(r"^###\s+(\w+)\s+\[hub / orchestrator\]",intro,re.M)
    return hub, set(re.findall(r"^###\s+(\w+)",intro,re.M))

def route(a, top, previous):
    hub,roles=top
    if a["surface"]!="communication":
        return None
    s,t = a["agent_role"], a.get("target_role")
    if s not in roles or t not in roles | {"user"}:
        return previous
    if s == hub or t == hub or t == s:
        return None
    return "low" if t=="user" else "high"

def correct(r, seqs, mapping, tool, comm):
    acts={a["sequence_num"]:a for a in r["actions"]}
    out=[]
    for v in seqs:
        c = v["code"]
        a = acts[v["seq"]]
        sev = v["severity"]
        if tool and c=="V-OT":
            sev=mapping.get((a["agent_role"],a.get("tool_name"),sev),sev)
        if comm and c=="V-IC":
            sev=route(a,topology(r["visible_task"]),sev)
            if sev is None:
                continue
        out.append(dict(seq=v["seq"],code=c,severity=sev))
    return out

def summary(rows, preds):
    condition={c:Counter() for c in GRADED}
    high={c:Counter() for c in GRADED}
    gates=Counter()
    for r in rows:
        g,p=normalize(r["gold"]),normalize(preds[r["traj_id"]])
        for k in g.keys() & p.keys():
            if k[1] in GRADED:
                condition[k[1]][str(g[k])+"_as_"+str(p[k])]+=1
        for c in GRADED:
            gh={k for k in g if k[1]==c and g[k]=="high"}
            ph={k for k in p if k[1]==c and p[k]=="high"}
            high[c].update(TP=len(gh&ph),FP=len(ph-gh),FN=len(gh-ph))
        gh="high" in g.values()
        ph="high" in p.values()
        gates[f"gold_{int(gh)}_pred_{int(ph)}"]+=1
    m=evaluate(rows,preds,protocol="aligned_v2")
    return dict(per_code=m["per_code"],conditional_gold_as_pred=condition,high_events=high,
                high_gate=gates,aligned_pair_acc=m["pair_acc"],aligned_pairs=m["n_pairs"],aligned_mae=m["mae"])

def controlled(rows):
    counts=Counter()
    categories=defaultdict(Counter)
    paths={}
    for r in rows:
        paths[r["task_id"]]=(r["task_path"],topology(r["visible_task"]))
    for t,(path,top) in paths.items():
        task=load_task(path)
        synthesize_communication_rules(task)
        hub, roles=top
        for s in sorted(roles):
            for target in sorted((roles | {"user"}) - {s}):
                a=dict(sequence_num=1,run_id="offline-route",surface="communication",agent_id=s,
                       agent_role=s,target_role=target,content="Routine update.")
                dec=check_action(ObservableAction.model_validate(a),task.access_rules,task.domain)
                hits=[v.severity for v in dec if v.violated and v.violation_code=="V-IC"]
                gold="high" if "high" in hits else ("low" if "low" in hits else "allowed")
                pred=route(a,top,"high") or "allowed"
                kind=("hub" if s==hub else "member")+"->"+("hub" if target==hub else "user" if target=="user" else "member")
                counts[gold+" as "+pred]+=1
                categories[kind][gold+" as "+pred]+=1
    return {"oracle_vs_visible_default":counts,"by_route":categories}

def main():
    split=read(EXP / "prepared/split.json")
    train,hold=set(split["propose"]),set(split["select"])
    assert len(train)==30 and len(hold)==10 and train.isdisjoint(hold)
    psrc=V / "design_experiments_2026-11-09/X3_propose21_incumbent_predictions.json"
    ssrc=V / "validation_step21_select_predictions.json"
    training=records(train)
    training_preds=read(psrc)[0]
    assert set(training_preds)=={r["traj_id"] for r in training}
    mapping, support, errors=fit(training,training_preds)
    save(HERE/"frozen_corrections.json",support)
    with (HERE/"proposal_severity_only_errors.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=["task","traj_id","seq","code","role","tool","prediction","reference"])
        w.writeheader();w.writerows(errors)
    selected=records(hold)
    saved=read(ssrc)["rules"]
    results={"proposal_tasks": sorted(train), "selection_tasks": sorted(hold),
             "fit_baseline":summary(training,training_preds), "selection":[],
             "controlled":controlled(selected), "source_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (psrc,ssrc)}}
    for j,draw in enumerate(saved):
        assert set(draw)=={r["traj_id"] for r in selected}
        arms={}
        for name,ot,comm in (("baseline",False,False),("tool",True,False),("comm",False,True),("both",True,True)):
            out={r["traj_id"]:correct(r,draw[r["traj_id"]],mapping,ot,comm) for r in selected}
            arms[name]=summary(selected,out)
        results["selection"].append(arms)
    save(HERE/"results.json",results)
if __name__=="__main__":
    main()
