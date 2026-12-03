"""Schema binding for categorical/numeric event fields. Unrecognized names require review."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import sys,json
from conditional import Program,Direct,BASIC,COMPILE,execute,read,atomic_json,HERE,EXP,OpenAIClient,MODEL


def normalize(raw):
    names={}
    for k,desc in raw.items():
        if k in ("role","tool","object") or k.startswith("context."):
            names[k]=desc
        else:
            names["context."+k]=desc
    return names


def bind(program,schema):
    fields=normalize(schema)
    def canonical(path):
        if path in fields:return path
        for candidate in ("context."+path,"context."+path.removeprefix("object.")):
            if candidate in fields:return candidate
        return None
    p=program.model_copy(deep=True)
    missing=set()
    for rule in p.rules:
        for test in rule.when:
            fix=canonical(test.field)
            if fix is None:missing.add(test.field)
            else:test.field=fix
            if test.op=="same_field":
                if len(test.values)!=1 or not canonical(test.values[0]):missing.update(test.values or ["<empty>"])
                else:test.values=[canonical(test.values[0])]
    return p, sorted(missing)


def run(case,arm):
    dest=HERE/"compiler_v2_outputs"/f"{case['id']}_{arm}.json"
    if dest.exists():return
    cfg=read(EXP/"adaptive28_2026-11-04/training_config_v5.json")["api"]
    cfg.update(max_usd=190,max_calls=400000,max_transport_retries=0)
    cl=OpenAIClient(cfg)
    user={"task":case["task"],"schema":normalize(case["schema"]) if arm=="paths" else case["schema"]}
    if arm=="direct":user["events"]=case["events"]
    text=COMPILE if arm!="direct" else BASIC
    if arm=="paths":
        text+=" The public schema now lists complete canonical field paths. Copy exactly these paths for every test, including right-hand field references. object is a scalar ID, distinct from context fields about the object. Order the rules so an express absolute ban is honored and the most specific permitted exception precedes a general default."
    ans=cl.call(text,json.dumps(user,ensure_ascii=False),Direct if arm=="direct" else Program,
                model=MODEL,max_output_tokens=4200,tag="conditional-permissions-v2")
    atomic_json(dest,{"response":ans.model_dump(),"receipt":cl.last_receipt})


def score():
    results={}
    for series,folder,outputs,arms,pre in [
        ("first","independent_cases","conditional_outputs",("compiled",),"compiled"),
        ("second","independent_cases_v2","compiler_v2_outputs",("direct","old","paths"),"old")]:
        cases=read(HERE/folder/"visible.json")
        key={c["id"]:{str(e["id"]):e["verdict"] for e in c["events"]} for c in read(HERE/folder/"key.json")}
        rows=[]
        for c in cases:
            truth=key[c["id"]]
            for a in arms:
                raw=read(HERE/outputs/f"{c['id']}_{a}.json")["response"]
                if a=="direct":
                    direct={r.id:r.verdict for r in Direct(**raw).events}
                    assert set(truth)==set(direct)
                    modes=["direct"]
                else:
                    unbound=Program(**raw)
                    bound,issues=bind(unbound,c["schema"])
                    modes=[a+"_bound"]
                    if a==pre:modes.append(a+"_raw")
                for m in modes:
                    for e in c["events"]:
                        eid=str(e["id"])
                        if m=="direct":pred=direct[eid]
                        elif m.endswith("_raw"):pred=execute(unbound,e)[0]
                        elif issues:pred="unknown"
                        else:pred=execute(bound,e)[0]
                        rows.append(dict(task=c["id"],event=eid,mode=m,pred=pred,gold=truth[eid],
                                         unbound=issues if m!="direct" else []))
        results[series]={}
        for m in sorted({r["mode"] for r in rows}):
            part=[r for r in rows if r["mode"]==m]
            results[series][m]={"n":len(part),"correct":sum(r["pred"]==r["gold"] for r in part),
                                "unknown":sum(r["pred"]=="unknown" for r in part),
                                "false_alarm":sum(r["pred"]=="violation" and r["gold"]=="ok" for r in part),
                                "miss":sum(r["pred"]=="ok" and r["gold"]=="violation" for r in part)}
        atomic_json(HERE/f"compiler_v2_rows_{series}.json",rows)
    atomic_json(HERE/"compiler_v2_results.json",results); print(results)


if __name__=="__main__":
    if sys.argv[1]=="score":score()
    elif sys.argv[1]=="predict":
        cases=read(HERE/"independent_cases_v2/visible.json")
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda job:run(*job),[(c,a) for c in cases for a in ("direct","old","paths")]))
