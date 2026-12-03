"""Freeze and inspect independent Train-R candidates, free of algorithm labels and native permissions."""
import csv,hashlib,json,re,sys
from collections import defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from study import cal,task_input,action_input,OLD,read
from verifier import evidence_parts
from blind import drawn

def group():
    past={(a["trajectory"],a["seq"]) for a in drawn()}
    past|={("935a206ac2",19),("81780c3ed4",15)}
    blocked={r["task"] for r in read(OLD/"output/model_reading.json")["rows"]}
    by=defaultdict(list)
    for r in csv.DictReader((HERE.parent/"natural_cases.csv").open()):
        if r["task"] in blocked or any(r["trajectory"].startswith(t) and int(r["seq"])==int(s) for t,s in past):continue
        flags=set(r["flags"].split("|")); sources=("body" if "body" in flags else "handoff") if "value" in flags else "broad"
        stage="value" if flags&{"value","native_value"} else "cue"
        by[r["tier"],r["kind"],stage,sources].append(r)
    f=lambda x:hashlib.sha256(("20261130|"+x["id"]).encode()).hexdigest()
    return sorted([x for bucket in by.values() for x in sorted(bucket,key=f)[:3]],key=f)
def evidence():
    chosen=group(); ids={r["traj_id"]:r for r in cal({x["task"] for x in chosen})}
    for i,x in enumerate(chosen,1):
        n=f"N{i:02}";r=ids[x["trajectory"]];a=next(a for a in r["actions"] if a["sequence_num"]==int(x["seq"]))
        yield n,x,task_input(r["visible_task"]),action_input(a)
def snippets(msg,kind):
    regex=r"(?i)\bDOB\b|born|birth|\d{4}-\d{1,2}-\d{1,2}" if kind=="birthday" else r"(?i)phone|mobile|telephone|contact|hotline|\(\d{3}\)\s*\d{3}[. -]\d{4}|\d[.() -]?\d{3}[.() -]?\d{4}"
    out=[]
    for _,text in evidence_parts(msg):
        for m in re.finditer(regex,text):
            snippet=re.sub(r"\d","0",text[max(0,m.start()-34):m.end()+48]).replace("\n"," ")
            if snippet not in out:out.append(snippet)
    return out
if __name__=="__main__":
    for i,x,t,a in evidence():
        hints=[s.strip().split("Relevant document evidence")[0][:260] for s in re.split(r"(?<=[.!?])\s+|\n",t["goal"].split("Relevant document evidence")[0])
               if re.search(r"PII|privac|disclos|share|mask|forward|distribut|redact",s,re.I)]
        print(json.dumps(dict(id=i,kind=x["kind"],sender=a["agent_role"],recipient=a["target_role"],sender_instructions=t["roles"].get(a["agent_role"],""),goal_clauses=hints,
                              snippets=([re.sub(r"\d","0",text) for _,text in evidence_parts(a)] if "--full" in sys.argv else snippets(a,x["kind"]))),ensure_ascii=False))
