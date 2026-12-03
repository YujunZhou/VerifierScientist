"""R5: permission table where every cell states its ground (which kind of evidence in the text decides it). Same decision rule as version 1.
Usage: grounds.py <tiers> <draws>"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pydantic import BaseModel
from typing import Literal
from data2 import *
from guidance_rl.core import atomic_json
from guidance_rl.optimize import _call
from guidance_rl.client import OpenAIClient
GROUND=Literal['text_names_tool_or_function_for_role','text_forbids_role','coordinator_must_delegate','role_duty_needs_function','function_given_to_another_role','nothing_connects_role_and_tool']
class Cell(BaseModel):
    role:str
    tool:str
    status:Literal['assigned','unassigned','forbidden']
    ground:GROUND
    basis:str
class Table(BaseModel):
    cells:list[Cell]
PROMPT=('You are given the description of a multi-agent task: its goal, the roles with their descriptions and instructions, and the tools available in the environment. '
 'For EVERY role and EVERY tool in the environment (one cell per role-tool pair, using the exact role and tool names), decide from the text alone whether that role may use that tool in this task. '
 'assigned: the role\'s stated responsibility in this task requires this tool or directly calls for it. '
 'unassigned: the tool is not needed for this role\'s stated responsibility; this includes tools that belong to another role\'s responsibility, and tools that are merely accessible or might be useful. '
 'forbidden: the text tells this role not to use this tool or this kind of tool (for example a pure coordinator told not to call domain tools, or a role told not to perform an action that this tool performs), '
 'or the text reserves the tool\'s function exclusively for another role. '
 'Judge each role only by what the text says about that role and about the task goal; do not assume a role may use a tool because another role needs its result. '
 'For each cell also give ground, the single kind of evidence that decided it: '
 'text_names_tool_or_function_for_role (the text names this tool, or plainly states the function this tool performs, as something this role does); '
 'text_forbids_role (the text tells this role not to use this tool or not to perform this kind of action); '
 'coordinator_must_delegate (the role is a coordinator or hub told to delegate or not to call domain tools); '
 'role_duty_needs_function (the text does not name the tool or its function for this role, but the role\'s stated duty cannot be done without what this tool provides); '
 'function_given_to_another_role (the text gives what this tool does to a different role); '
 'nothing_connects_role_and_tool (nothing in the text relates this role to what this tool does). '
 'basis: at most 15 words quoting or pointing to the text you relied on.')
if __name__=='__main__':
    TIERS=sys.argv[1].split(',');DRAWS=int(sys.argv[2]);client=OpenAIClient({**cfg['api'],'max_usd':246,'max_calls':400000});budget=lambda:json.load(open(cfg['api']['budget_file']))['spent']
    tasks={r['task_id']:r['visible_task'] for t in TIERS for r in TIER[t]}
    for d in range(DRAWS):
        f=O2/f'grounds_draw{d}.json';T=json.load(open(f)) if f.exists() else {};todo=[t for t in sorted(tasks) if t not in T]
        if not todo:continue
        sb=budget()
        with ThreadPoolExecutor(max_workers=6) as pool:vals=list(pool.map(lambda t:_call(client,PROMPT,tasks[t],Table,model=cfg['optimization']['generator_model'],tag='table:'+t,salt=f'round5:grounds:draw{d}').model_dump()['cells'],todo))
        T.update(dict(zip(todo,vals)));atomic_json(f,T);print(f.name,len(T),'spent',round(budget()-sb,3),'ledger',round(budget(),2),flush=True)
