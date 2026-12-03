"""R4: is the residual error a reading error or missing information? Same instruction (version 1), stronger reader.
Usage: strong.py <name> <model> <effort> <tiers> <draws>"""
import sys
from concurrent.futures import ThreadPoolExecutor
from data2 import *
from guidance_rl.core import atomic_json
from guidance_rl.optimize import _call
from guidance_rl.client import OpenAIClient
sys_argv=sys.argv[:];sys.argv=[sys.argv[0],'0','v1','0'];import table as TB;sys.argv=sys_argv
NAME,MODEL,EFF,TIERS,DRAWS=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4].split(','),int(sys.argv[5]);PV=sys.argv[6] if len(sys.argv)>6 else 'v1'
client=OpenAIClient({**cfg['api'],'max_usd':246,'max_calls':400000,'reasoning_effort':EFF});budget=lambda:json.load(open(cfg['api']['budget_file']))['spent']
tasks={r['task_id']:r['visible_task'] for t in TIERS for r in TIER[t]}
for d in range(DRAWS):
    f=O2/f'all_table_{NAME}_draw{d}.json';T=json.load(open(f)) if f.exists() else {};todo=[t for t in sorted(tasks) if t not in T]
    if not todo:continue
    if budget()>230:print('guard');sys.exit(0)
    sb=budget()
    with ThreadPoolExecutor(max_workers=8) as pool:vals=list(pool.map(lambda t:_call(client,TB.PROMPTS[PV],tasks[t],TB.Table,model=MODEL,tag='table:'+t,salt=f'round4:{NAME}:draw{d}').model_dump()['cells'],todo))
    T.update(dict(zip(todo,vals)));atomic_json(f,T);print(f.name,len(T),'spent',round(budget()-sb,3),'ledger',round(budget(),2),flush=True)
