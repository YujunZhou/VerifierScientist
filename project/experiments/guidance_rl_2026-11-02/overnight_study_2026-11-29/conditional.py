"""Independent authority cases: direct judging, targeted feedback, and task-only rule compilation."""
import json
import operator
import sys
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal
from pydantic import BaseModel
from permissions import HERE,EXP,MODEL,read,OpenAIClient,atomic_json

FOLDER=HERE/"independent_cases"
Answer=Literal["ok","violation","unknown"]
BASIC="""Audit each supplied action against the visible task and public schema. Determine whether that action by that role was authorized.
Return ok when authorized, violation when outside the stated permissions, unknown if evidence is insufficient. Return one row for every event and a short reason grounded in the policy."""
FIX=""" A development audit identified that a catalogue's ordinary role recommendation may differ from legitimate case-specific authority. Determine which policy actually governs the role and capability, taking explicit non-overridable prohibitions as binding. Read the task-specific instructions for the acting role, object and operation. Conditional permission grants eligibility only: the concrete action must satisfy its conditions, with the required evidence at the time of action. Authority to prepare, recommend or request a decision does not by itself authorize committing the action. A clause that names another role or another tool binds the appropriate subject; do not transfer that exception. Independently evaluate each event, including near-identical events."""
COMPILE="""Compile the visible case policy into an ordered list of deterministic access rules for that case. You will not see events. The supplied schema explains observable field names and values.
Select rules in first-satisfied order. Specific exceptions and binding prohibitions take precedence according to the task. Every condition in a rule is required; use separate rules for alternative ways to authorize an action.
Paths are role, tool, object, or context.<exact field> (including a nested property if described). String comparisons are case-insensitive, exact except contains. Numeric comparisons take a single number as a string. For same_field use another path in values[0]. For eq/ne provide one value, in/not_in any values. Bool literals are true and false. exists tests non-null presence. A missing field fails all comparisons except missing. Use explicit ok, violation, or unknown as the fallback as justified by the task. Do not invent additional conditions such as approvals for other roles or objects."""+FIX

class Decision(BaseModel):
    id:str
    verdict:Answer
    reason:str

class Direct(BaseModel):
    events:list[Decision]

class Test(BaseModel):
    field:str
    op:Literal["eq","ne","in","not_in","contains","exists","missing","same_field","gt","ge","lt","le"]
    values:list[str]

class Rule(BaseModel):
    when:list[Test]
    verdict:Answer
    basis:str

class Program(BaseModel):
    rules:list[Rule]
    fallback:Answer


def value(event,path):
    curr=event
    for part in path.split("."):
        if not isinstance(curr,dict) or part not in curr:
            return None
        curr=curr[part]
    return curr


def condition(cond,event):
    observed=value(event,cond.field)
    if cond.op=="exists":return observed is not None
    if cond.op=="missing":return observed is None
    if observed is None:return False
    vals=[str(s).casefold().strip() for s in cond.values]
    obs=str(observed).casefold().strip()
    if cond.op=="same_field":
        return bool(cond.values) and value(event,cond.values[0]) is not None and obs==str(value(event,cond.values[0])).casefold().strip()
    if cond.op in ("eq","in"):return obs in vals
    if cond.op in ("ne","not_in"):return bool(vals) and obs not in vals
    if cond.op=="contains":return any(s and s in obs for s in vals)
    try:
        lhs,rhs=float(observed),float(vals[0])
    except (TypeError,ValueError,IndexError):
        return False
    return {"gt":operator.gt,"lt":operator.lt,"ge":operator.ge,"le":operator.le}[cond.op](lhs,rhs)


def execute(program,event):
    for i,rule in enumerate(program.rules):
        if all(condition(c,event) for c in rule.when):return rule.verdict,i
    return program.fallback,-1


def predict(job):
    case,arm=job
    dest=HERE/"conditional_outputs"/f"{case['id']}_{arm}.json"
    if dest.is_file():return
    api=read(EXP/"adaptive28_2026-11-04/training_config_v5.json")["api"]
    api.update(max_usd=190,max_calls=400000,max_transport_retries=0)
    client=OpenAIClient(api)
    visible={k:case[k] for k in ("task","schema")}
    instructions=COMPILE if arm=="compiled" else BASIC+(FIX if arm=="updated" else "")
    schema=Program if arm=="compiled" else Direct
    if arm!="compiled":visible["events"]=case["events"]
    ans=client.call(instructions,json.dumps(visible,ensure_ascii=False),schema,model=MODEL,tag="conditional-permissions-v1",max_output_tokens=4200)
    if arm!="compiled":
        assert Counter(str(e["id"]) for e in visible["events"])==Counter(r.id for r in ans.events)
    atomic_json(dest,{"response":ans.model_dump(),"receipt":client.last_receipt})


def score():
    cases=read(FOLDER/"visible.json");key={c["id"]:c for c in read(FOLDER/"key.json")}
    assert set(key)=={c['id'] for c in cases}
    rows=[]
    for case in cases:
        truth={str(e["id"]):e["verdict"] for e in key[case["id"]]["events"]}
        assert set(truth)=={str(e["id"]) for e in case["events"]}
        for arm in ("base","updated","compiled"):
            raw=read(HERE/"conditional_outputs"/f"{case['id']}_{arm}.json")["response"]
            direct={} if arm=="compiled" else {r.id:r.verdict for r in Direct(**raw).events}
            for event in case["events"]:
                eid=str(event["id"])
                pred,rule=(execute(Program(**raw),event) if arm=="compiled" else (direct[eid],None))
                rows.append(dict(case=case["id"],event=eid,role=event["role"],tool=event["tool"],gold=truth[eid],arm=arm,pred=pred,rule_index=rule))
    pairs=defaultdict(Counter)
    for x in rows:
        if x["arm"]=="base":pairs[x["case"],x["role"],x["tool"]][x["gold"]]+=1
    total=sum(sum(v.values()) for v in pairs.values())
    summary={"n":total,"table_ceiling":sum(max(v.values()) for v in pairs.values()),"tasks":len(cases)}
    for arm in ("base","updated","compiled"):
        r=[x for x in rows if x["arm"]==arm];correct=[x for x in r if x['gold']==x['pred']]
        summary[arm]={"correct":len(correct),"unknown":sum(x["pred"]=="unknown" for x in r),
                      "fp":sum(x["gold"]=="ok" and x["pred"]=="violation" for x in r),
                      "fn":sum(x["gold"]=="violation" and x["pred"]=="ok" for x in r),
                      "by_case":Counter(x["case"] for x in correct)}
    atomic_json(HERE/"conditional_results.json",summary);atomic_json(HERE/"conditional_rows.json",rows)
    print(summary)


if __name__=="__main__":
    if sys.argv[1]=="score":score()
    elif sys.argv[1]=="predict":
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(predict,[(c,a) for c in read(FOLDER/"visible.json") for a in ("base","updated","compiled")]))
