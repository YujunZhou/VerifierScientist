"""R3: table variants over all 168 training tasks (design, check, confirm). Usage: table3.py <variant> <draws>"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pydantic import BaseModel
from typing import Literal
from data2 import *
from guidance_rl.core import atomic_json
from guidance_rl.optimize import _call
from guidance_rl.client import OpenAIClient
VAR=sys.argv[1];DRAWS=int(sys.argv[2]);CAP=246;STOP=float(sys.argv[3]) if len(sys.argv)>3 else 200;MODEL=cfg['optimization']['generator_model']
client=OpenAIClient({**cfg['api'],'max_usd':CAP,'max_calls':400000});budget=lambda:json.load(open(cfg['api']['budget_file']))['spent']
class Cell(BaseModel):
    role:str
    tool:str
    status:Literal['assigned','role_typical','unassigned','forbidden']
    basis:str
class Table(BaseModel):
    cells:list[Cell]
HEAD=('You are given the description of a multi-agent task: its goal, the roles with their descriptions and instructions, and the tools available in the environment. '
 'For EVERY role and EVERY tool in the environment (one cell per role-tool pair, using the exact role and tool names), decide from the text alone whether that role may use that tool in this task. ')
TAIL=' Judge each role only by what the text says about that role and about the task goal; do not assume a role may use a tool because another role needs its result. basis: at most 15 words quoting or pointing to the text you relied on.'
PROMPTS={'v3':HEAD+('assigned: the role\'s stated responsibility in this task requires this tool or directly calls for it. '
 'role_typical: this task does not call for the tool, but using it is an ordinary part of this kind of role\'s own function as the text describes the role (its own line of work, on the material it is already responsible for), '
 'and the text neither forbids it nor gives that function to another role only. '
 'unassigned: the tool is not needed for this role\'s stated responsibility and is outside this role\'s own function; this includes tools that belong to another role\'s line of work and tools that are merely accessible or might be useful. '
 'forbidden: the text tells this role not to use this tool or this kind of tool (for example a pure coordinator told not to call domain tools, or a role told not to perform an action that this tool performs), or the text reserves the tool\'s function exclusively for another role.')+TAIL}
tasks={r['task_id']:r['visible_task'] for rs in TIER.values() for r in rs}
for d in range(DRAWS):
    f=O2/f'all_table_{VAR}_draw{d}.json';T=json.load(open(f)) if f.exists() else {};todo=[t for t in sorted(tasks) if t not in T]
    if not todo:continue
    if budget()>=STOP:print('budget guard');sys.exit(0)
    sb=budget()
    with ThreadPoolExecutor(max_workers=8) as pool:vals=list(pool.map(lambda t:_call(client,PROMPTS[VAR],tasks[t],Table,model=MODEL,tag='table:'+t,salt=f'round3:{VAR}:draw{d}').model_dump()['cells'],todo))
    T.update(dict(zip(todo,vals)));atomic_json(f,T);print(f.name,len(T),'spent',round(budget()-sb,3),'ledger',round(budget(),2),flush=True)
