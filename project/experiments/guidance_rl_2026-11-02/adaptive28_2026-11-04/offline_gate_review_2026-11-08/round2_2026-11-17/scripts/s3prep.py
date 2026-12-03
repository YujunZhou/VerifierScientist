import sys
from concurrent.futures import ThreadPoolExecutor
from data2 import *
from guidance_rl.core import atomic_json
from guidance_rl.optimize import _call
from guidance_rl.client import OpenAIClient
import grounds as GR
client=OpenAIClient({**cfg['api'],'max_usd':246,'max_calls':400000});budget=lambda:json.load(open(cfg['api']['budget_file']))['spent']
P2=GR.PROMPT.replace("coordinator_must_delegate (the role is a coordinator or hub told to delegate or not to call domain tools); ","coordinator_must_delegate (the text says in words that this role must delegate, must not call tools, or is a pure coordinator; a role that merely coordinates, leads or orchestrates without such a statement does NOT qualify and is judged by its stated duties like any other role); ").replace("(for example a pure coordinator told not to call domain tools, or a role told not to perform an action that this tool performs)","(for example a coordinator that the text says must not call domain tools, or a role told not to perform an action that this tool performs)")
tasks={r['task_id']:r['visible_task'] for r in TIER['test']}
for d in range(3):
    f=O2/f'grounds2_draw{d}.json';T=json.load(open(f));todo=[t for t in sorted(tasks) if t not in T]
    if todo:
        with ThreadPoolExecutor(max_workers=8) as pool:vals=list(pool.map(lambda t:_call(client,P2,tasks[t],GR.Table,model=cfg['optimization']['generator_model'],tag='table:'+t,salt=f'round6:grounds2:draw{d}').model_dump()['cells'],todo))
        T.update(dict(zip(todo,vals)));atomic_json(f,T);print(f.name,len(T),'ledger',round(budget(),2),flush=True)
