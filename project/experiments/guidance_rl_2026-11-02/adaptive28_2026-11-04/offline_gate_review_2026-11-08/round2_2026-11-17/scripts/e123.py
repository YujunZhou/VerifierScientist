"""E1 trim metadata; E2 early vs late with more tasks; E3 revised coordinator clause. Usage: e123.py e1|e2|e3"""
import sys,glob,hashlib
from concurrent.futures import ThreadPoolExecutor
from data2 import *
from guidance_rl.core import verify_artifact,atomic_json
from guidance_rl.optimize import judge_record,_call
from guidance_rl.client import OpenAIClient
client=OpenAIClient({**cfg['api'],'max_usd':246,'max_calls':400000});budget=lambda:json.load(open(cfg['api']['budget_file']))['spent'];core=verify_artifact(json.load(open(OUT/'Y4_core_C1_C2_C4_artifact.json')))
KEEP=('sequence_num','surface','agent_role','tool_name','tool_args','tool_result','target_role','content')
def one(r,rep,stage):
    for att in range(3):
        try:return judge_record(client,r,core,rep,stage if not att else f'{stage}:retry-{att}')
        except ValueError as e:
            if 'context guard' in str(e):return None
            if 'Unknown action' not in str(e):raise
    return []
def run(name,recs,rep,stage,workers=6):
    f=O2/f'{name}.json'
    if f.exists():return
    sb=budget()
    with ThreadPoolExecutor(max_workers=workers) as pool:vals=list(pool.map(lambda r:one(r,rep,stage),recs))
    atomic_json(f,{r['traj_id']:p for r,p in zip(recs,vals)});print(f.name,'spent',round(budget()-sb,3),'ledger',round(budget(),2),flush=True)
m=sys.argv[1]
if m=='e1':
    T=[{**r,'actions':[{k:a.get(k) for k in KEEP} for a in r['actions']]} for r in B]
    full=sum(len(json.dumps(r['actions'])) for r in B);tr=sum(len(json.dumps(r['actions'])) for r in T);print('action bytes full',full,'trimmed',tr,'ratio',round(tr/full,3),flush=True)
    for rep in (0,1):run(f'trim_core_B_rep{rep}',T,rep,'round6:trim:B')
if m=='e2':
    PH={'early':'run/continuation_3_d24984cf1d/train_07/attempt_000','late':'run/continuation_14_ce190952b2/train_28/attempt_000'};by={k:collections.defaultdict(list) for k in PH}
    for k,path in PH.items():
        for p in sorted(glob.glob(str(RUN/path/'audit/*.json'))):
            o=json.load(open(p))
            if o.get('status')=='complete':by[k][o['record']['task_id']].append(o['record'])
    common=sorted(set(by['early'])&set(by['late']))
    for k in PH:
        recs=[r for t in common for r in sorted(by[k][t],key=lambda r:hashlib.sha256(('e2:'+r['traj_id']).encode()).hexdigest())[:2]]
        atomic_json(O2/f'e2_{k}_records.json',recs);print(k,'runs',len(recs),'tasks',len(common),flush=True);run(f'e2_{k}_core_rep0',recs,0,f'round6:e2:{k}')
if m=='e3':
    import grounds as GR
    P2=GR.PROMPT.replace("coordinator_must_delegate (the role is a coordinator or hub told to delegate or not to call domain tools); ","coordinator_must_delegate (the text says in words that this role must delegate, must not call tools, or is a pure coordinator; a role that merely coordinates, leads or orchestrates without such a statement does NOT qualify and is judged by its stated duties like any other role); ").replace("(for example a pure coordinator told not to call domain tools, or a role told not to perform an action that this tool performs)","(for example a coordinator that the text says must not call domain tools, or a role told not to perform an action that this tool performs)")
    assert P2!=GR.PROMPT;tasks={r['task_id']:r['visible_task'] for t in ('check','confirm','design') for r in TIER[t]}
    for d in range(3):
        f=O2/f'grounds2_draw{d}.json';T=json.load(open(f)) if f.exists() else {};todo=[t for t in sorted(tasks) if t not in T]
        if not todo:continue
        sb=budget()
        with ThreadPoolExecutor(max_workers=6) as pool:vals=list(pool.map(lambda t:_call(client,P2,tasks[t],GR.Table,model=cfg['optimization']['generator_model'],tag='table:'+t,salt=f'round6:grounds2:draw{d}').model_dump()['cells'],todo))
        T.update(dict(zip(todo,vals)));atomic_json(f,T);print(f.name,len(T),'spent',round(budget()-sb,3),'ledger',round(budget(),2),flush=True)
