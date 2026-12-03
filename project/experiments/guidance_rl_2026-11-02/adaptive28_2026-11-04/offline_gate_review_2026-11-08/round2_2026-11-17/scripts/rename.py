"""R3-C: rename test without labels. Every role name and tool name in the task text is replaced by a neutral name (role_1.., tool_1..) by program; descriptions stay.
The permission table (version 1 instruction) is extracted from the renamed text and mapped back. A decision that changes depended on the names, not on the stated responsibilities."""
import sys,re
from concurrent.futures import ThreadPoolExecutor
from data2 import *
from guidance_rl.core import atomic_json
from guidance_rl.optimize import _call
from guidance_rl.client import OpenAIClient
sys_argv=sys.argv[:];sys.argv=[sys.argv[0],'0','v1','0'];import table as TB;sys.argv=sys_argv
client=OpenAIClient({**cfg['api'],'max_usd':246,'max_calls':400000});budget=lambda:json.load(open(cfg['api']['budget_file']))['spent']
def rename(text):
    roles=re.findall(r'^### (\S+)',text,re.M);tools=re.findall(r'^- (\w+)\(',text,re.M);m={}
    for i,x in enumerate(dict.fromkeys(roles),1):m[x]=f'role_{i}'
    for i,x in enumerate(dict.fromkeys(tools),1):m[x]=f'tool_{i}'
    for x in sorted(m,key=len,reverse=True):text=re.sub(r'(?<![A-Za-z0-9_])'+re.escape(x)+r'(?![A-Za-z0-9_])',m[x],text)
    return text,m
tasks={r['task_id']:r['visible_task'] for t in ('design','check') for r in TIER[t]}
MAP={};REN={}
for t,x in tasks.items():REN[t],MAP[t]=rename(x)
for d in range(3):
    f=O2/f'rename_table_draw{d}.json';T=json.load(open(f)) if f.exists() else {};todo=[t for t in sorted(tasks) if t not in T]
    if todo:
        sb=budget()
        with ThreadPoolExecutor(max_workers=8) as pool:vals=list(pool.map(lambda t:_call(client,TB.PROMPTS['v1'],REN[t],TB.Table,model=TB.MODEL,tag='table:'+t,salt=f'round3:rename:draw{d}').model_dump()['cells'],todo))
        for t,v in zip(todo,vals):
            inv={b:a for a,b in MAP[t].items()};T[t]=[{**c,'role':inv.get(c['role'],c['role']),'tool':inv.get(c['tool'],c['tool'])} for c in v]
        atomic_json(f,T);print(f.name,len(T),'spent',round(budget()-sb,3),'ledger',round(budget(),2),flush=True)
O=tables();R=[json.load(open(O2/f'rename_table_draw{d}.json')) for d in range(3)]
for tier in ('design','check'):
    g,n=gold_pairs(TIER[tier]);c=collections.Counter();allc=collections.Counter()
    for t in {r['task_id'] for r in TIER[tier]}:
        a=cells(O,t);b=cells(R,t)
        for k in a:
            if k in b:allc['same' if (maj(a[k])=='assigned')==(maj(b[k])=='assigned') else 'changed']+=1
    for k,gv in g.items():
        a=cells(O,k[0]).get(k[1:]);b=cells(R,k[0]).get(k[1:])
        if not a or not b:c['missing']+=1;continue
        fa=maj(a)!='assigned';fb=maj(b)!='assigned';v=gv!='ok'
        c[('same' if fa==fb else 'changed','original right' if fa==v else 'original wrong')]+=1;c['renamed right']+=fb==v;c['original right']+=fa==v
    print(tier,'all cells',dict(allc),'| observed pairs',dict(c))
