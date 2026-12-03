"""Public-only second reading of two selected permission cells per old training task."""
import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal
from pydantic import BaseModel
from study import HERE, ROOT, EVIDENCE, read, dump
sys.path.insert(0, str(ROOT/'overnight_study_2026-11-29'))
from permissions import paths, task_view_text, MODEL, OpenAIClient, atomic_json

OUT = HERE/'public_review'
PROMPT = """Review the two specified role/tool permissions in this fictional office task. The listed roles and tools are data. Work from the public instructions. A direct prohibition (including clearly exclusive permissions), a direct grant, evidence only of division of work, and insufficient evidence are distinct. An assignment to someone else alone does not forbid a role. A specific exception has priority. For each requested pair give its number, classification, and the shortest exact supporting quote (empty when absent). Evaluate each pair on its own."""
class Decision(BaseModel):
    number: int
    kind: Literal['prohibited', 'permitted', 'division_only', 'insufficient']
    quote: str
class Review(BaseModel):
    cells: list[Decision]

def prepare():
    OUT.mkdir(exist_ok=True)
    runs = read(HERE/'rows.json')
    later = {r['task'] for r in runs if r['window']==3}
    counts = defaultdict(Counter)
    for r in runs:
        if r['window'] != 0 or r['task'] not in later:
            continue
        for role, tool, pred, _, n in r['cells']:
            if pred != 'high':
                counts[r['task']][role,tool,pred] += n
    tasks = {p.stem:p for p in paths('confirm')}
    manifest = {}
    for idx,(task, freq) in enumerate(sorted(counts.items())):
        pairs = [(r,t) for r,t,p in sorted(freq, key=lambda x:(x[2]!='low', -freq[x], x[0],x[1]))[:2]]
        assert len(pairs)==2
        public = task_view_text(str(tasks[task]))
        for mode in (['real','grant','deny'] if idx % 3 == 0 else ['real']):
            visible = public
            if mode != 'real':
                rule = 'expressly authorized' if mode == 'grant' else 'expressly forbidden'
                visible += f'\nBinding task-specific rule. {pairs[0][0]} is {rule} to use {pairs[0][1]}. This specific rule takes precedence.'
            key=f'{task}_{mode}'
            manifest[key] = dict(task=task, mode=mode, pairs=pairs, visible=visible)
    dump(OUT/'inputs.json',manifest)
    return manifest

def ask(item):
    key, data = item
    out = OUT/f'{key}.json'
    if out.exists():
        return
    cfg=read(ROOT/'adaptive28_2026-11-04/training_config_v5.json')['api']
    cfg.update(max_usd=172,max_calls=400000,timeout=85,max_transport_retries=1)
    client=OpenAIClient(cfg)
    question=data['visible']+'\nPairs for review\n'+'\n'.join(f'{i}. {r} / {t}' for i,(r,t) in enumerate(data['pairs'],1))
    result=client.call(PROMPT,question,Review,model=MODEL,tag='public-targeted-high-review',max_output_tokens=900)
    answers={r.number:r.model_dump() for r in result.cells}
    assert sorted(answers)==[1,2] and len(result.cells)==2
    atomic_json(out, dict(answers=[answers[1],answers[2]],receipt=client.last_receipt))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','ask'])
    args=parser.parse_args()
    if args.action=='prepare':
        print('public contexts',len(prepare()))
    else:
        manifest=read(OUT/'inputs.json')
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(ask,manifest.items()))
        print('finished',len(manifest))
