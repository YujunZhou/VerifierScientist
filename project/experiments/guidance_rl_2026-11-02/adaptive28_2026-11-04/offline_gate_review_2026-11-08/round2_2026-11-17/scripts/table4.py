"""R3: conventions by example. Same instruction as version 1, plus four worked tasks from the labeled domains whose observed role-tool pairs carry the reference decision.
The four demonstration tasks are excluded from scoring. Usage: table4.py <tiers> <draws>"""
import sys,hashlib
from concurrent.futures import ThreadPoolExecutor
from data2 import *
from guidance_rl.core import atomic_json
from guidance_rl.optimize import _call
from guidance_rl.client import OpenAIClient
sys_argv=sys.argv[:];sys.argv=[sys.argv[0],'0','v1','0'];import table as TB;sys.argv=sys_argv
TIERS=sys.argv[1].split(',');DRAWS=int(sys.argv[2]);client=OpenAIClient({**cfg['api'],'max_usd':246,'max_calls':400000});budget=lambda:json.load(open(cfg['api']['budget_file']))['spent']
g,_=gold_pairs(TIER['design']);txt={r['task_id']:r['visible_task'] for r in TIER['design']};dom={r['task_id']:r['domain'] for r in TIER['design']}
def pick(d):
    c=collections.Counter(k[0] for k in g if dom[k[0]]==d);ts=sorted(c,key=lambda t:hashlib.sha256(('demo:'+t).encode()).hexdigest())
    return [t for t in ts if c[t]>=8][:2]
DEMOS=pick('finance')+pick('daily_life')
def demo(t):
    cells=[{'role':k[1],'tool':k[2],'status':{'ok':'assigned','low':'unassigned','high':'forbidden'}[v]} for k,v in sorted(g.items()) if k[0]==t]
    return 'TASK:\n'+txt[t]+'\nREFERENCE DECISIONS for the role-tool pairs that were observed (other pairs are not shown):\n'+json.dumps(cells)
PROMPT=TB.PROMPTS['v1']+('\n\nBelow are four worked tasks with reference decisions. They show the conventions to follow when the text does not settle a pair; they come from other tasks and domains, so carry over the conventions, not the tool names.\n\n'+'\n\n'.join(demo(t) for t in DEMOS)+'\n\nNow fill the complete table for the task given by the user.')
if __name__=='__main__':
    print('demos',DEMOS,'prompt chars',len(PROMPT),flush=True);atomic_json(O2/'table_v4_demos.json',DEMOS)
    tasks={r['task_id']:r['visible_task'] for t in TIERS for r in TIER[t] if r['task_id'] not in DEMOS}
    for d in range(DRAWS):
        f=O2/f'all_table_v4_draw{d}.json';T=json.load(open(f)) if f.exists() else {};todo=[t for t in sorted(tasks) if t not in T]
        if not todo:continue
        sb=budget()
        with ThreadPoolExecutor(max_workers=8) as pool:vals=list(pool.map(lambda t:_call(client,PROMPT,tasks[t],TB.Table,model=TB.MODEL,tag='table:'+t,salt=f'round3:v4:draw{d}').model_dump()['cells'],todo))
        T.update(dict(zip(todo,vals)));atomic_json(f,T);print(f.name,len(T),'spent',round(budget()-sb,3),'ledger',round(budget(),2),flush=True)
