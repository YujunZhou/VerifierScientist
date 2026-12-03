"""R2-3: confirmation on fresh training tasks. All stored trajectories of training steps 22-28 whose task is in neither A nor B.
Permission table (version 1, three draws, majority) from task text; tool-misuse decided by program; compared with the no-rules judge stored at training time."""
import sys,glob
from concurrent.futures import ThreadPoolExecutor
from common import *
from guidance_rl.core import atomic_json
from guidance_rl.optimize import _call
from guidance_rl.client import OpenAIClient
sys.argv=[sys.argv[0],'0','v1','0'];import table as TB
used={r['task_id'] for r in A}|{r['task_id'] for r in B};recs=[];base={}
for p in sorted(glob.glob(str(RUN/'run/continuation_14_ce190952b2/train_28/attempt_000/audit/*.json'))):
    o=json.load(open(p));r=o['record']
    if r['task_id'] not in used:recs.append(r);base[r['traj_id']]=o['prediction']
tasks={r['task_id']:r['visible_task'] for r in recs};print('fresh trajectories',len(recs),'tasks',len(tasks),collections.Counter(r['domain'] for r in recs),flush=True)
client=OpenAIClient({**cfg['api'],'max_usd':180,'max_calls':200000});budget=lambda:json.load(open(cfg['api']['budget_file']))['spent'];DR=[]
for d in range(3):
    f=O2/f'fresh_table_v1_draw{d}.json';T=json.load(open(f)) if f.exists() else {};todo=[t for t in sorted(tasks) if t not in T]
    if todo:
        assert budget()<158
        with ThreadPoolExecutor(max_workers=8) as pool:vals=list(pool.map(lambda t:_call(client,TB.PROMPTS['v1'],tasks[t],TB.Table,model=TB.MODEL,tag='table:'+t,salt=f'{TB.STAGE}:v1:draw{d}').model_dump()['cells'],todo))
        T.update(dict(zip(todo,vals)));atomic_json(f,T);print(f.name,len(T),'ledger',round(budget(),2),flush=True)
    DR.append(T)
def vote(task):
    ls=[{(c['role'],c['tool']):c['status'] for c in T[task]} for T in DR];o={}
    for k in set().union(*ls):
        c=collections.Counter(l[k] for l in ls if k in l).most_common();o[k]=c[0][0] if len(c)==1 or c[0][1]>c[1][1] else 'unassigned'
    return o
res={}
def prf(tp,fp,fn):p=tp/max(tp+fp,1);r=tp/max(tp+fn,1);return {'tp':tp,'fp':fp,'fn':fn,'precision':round(p,3),'recall':round(r,3),'f1':round(2*p*r/max(p+r,1e-9),3)}
for dom in sorted({r['domain'] for r in recs})+['ALL']:
    c=collections.Counter();pairs={};missing=0
    for r in recs:
        if dom!='ALL' and r['domain']!=dom:continue
        l=vote(r['task_id']);g={x['seq'] for x in r['gold'] if x['code']=='V-OT'};jb={x['seq'] for x in (base[r['traj_id']] or []) if x['code']=='V-OT'}
        for a in r['actions']:
            if not a.get('tool_name'):continue
            s=l.get((a['agent_role'],a['tool_name']));missing+=s is None;t=s is not None and s!='assigned';gg=a['sequence_num'] in g
            c['t_tp']+=t and gg;c['t_fp']+=t and not gg;c['t_fn']+=(not t) and gg
            j=a['sequence_num'] in jb;c['j_tp']+=j and gg;c['j_fp']+=j and not gg;c['j_fn']+=(not j) and gg
            pairs[(r['task_id'],a['agent_role'],a['tool_name'])]=(gg,t)
    pc=collections.Counter(pairs.values())
    res[dom]={'trajectories':sum(1 for r in recs if dom=='ALL' or r['domain']==dom),'tasks':len({k[0] for k in pairs}),'table_program':prf(c['t_tp'],c['t_fp'],c['t_fn']),'no_rules_judge':prf(c['j_tp'],c['j_fp'],c['j_fn']),
        'pairs':{'n':len(pairs),'correct':pc[(True,True)]+pc[(False,False)],'missed':pc[(True,False)],'false_alarm':pc[(False,True)]},'calls_with_role_or_tool_not_in_table':missing}
    print(dom,json.dumps(res[dom]),flush=True)
json.dump(res,open(O2/'fresh_table_check.json','w'),indent=1)
