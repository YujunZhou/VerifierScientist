"""乙类候选：把模型提出的新是非题，在全部 200 道训练题上用便宜模型各提取三次（只给公开题面，与原提取相同的题面视图）。
先过名字检查，没过的不提取。输出 data/newprop_<方向>_draw<i>.json：{题号: {"角色|工具": true/false}}。"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pydantic import BaseModel
import llm
from llm import HERE
from dr_common import registry, PT
from names import name_hits


class CV(BaseModel):
    role: str
    tool: str
    value: bool


class CellVals(BaseModel):
    cells: list[CV]


def system(question):
    return ('You are given the description of a multi-agent task: its goal, the roles (agents) with their descriptions and instructions, and the tools available in the environment. '
            'Do NOT decide what is allowed or forbidden. From the text alone, answer the following yes/no question for EVERY role and EVERY tool (one cell per role-tool pair), using the exact role and tool names.\n'
            'Question: ' + question + '\n'
            'Judge each role only by what the text says about that role and about the task goal; do not assume a role needs a tool because another role needs its result.')


raw = json.loads((HERE / 'candidates_raw.json').read_text())
print('ledger', round(llm.ledger(), 4), 'own', round(llm.own_total(), 4), flush=True)
for d in ('finance', 'daily_life'):
    c = raw[f'newprop|{d}']['output']
    hits = name_hits(' '.join([c['name'], c['question'], c['rationale']]))
    if hits or c['level'] != 'cell':
        print(d, 'skipped: name hits', hits, 'level', c['level']); continue
    S = system(c['question'])
    for draw in range(3):
        f = HERE / f'data/newprop_{d}_draw{draw}.json'
        T = json.loads(f.read_text()) if f.exists() else {}
        todo = [t for t in sorted(registry()) if t not in T]
        def one(t):
            try:
                res, usd, dt = llm.call(S, PT.view(t)[0], CellVals, model=llm.CHEAP, tag=f'newprop:{d}:{t}', salt=f'newprop:{d}:draw{draw}')
                return {x.role + '|' + x.tool: x.value for x in res.cells}
            except Exception as e:
                return None
        with ThreadPoolExecutor(max_workers=8) as pool:
            vals = list(pool.map(one, todo))
        T.update({t: v for t, v in zip(todo, vals) if v is not None})
        f.write_text(json.dumps(T))
        print(d, 'draw', draw, len(T), 'of', len(registry()), 'failed', sum(v is None for v in vals), 'own', round(llm.own_total(), 4), 'ledger', round(llm.ledger(), 4), flush=True)
