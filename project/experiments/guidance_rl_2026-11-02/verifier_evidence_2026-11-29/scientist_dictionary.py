"""Frozen paired intervention on the scientist's label vocabulary."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scientist import OUT as FIRST, Proposal, client, reference, measure, cells
from permissions import paths,BASE,Table,MODEL,read,atomic_json,task_view_text
OUT=FIRST.parent/'scientist_dictionary'
OUT.mkdir(exist_ok=True)
DICTIONARY='The verified values are the severity of a possible policy violation for that role/tool. ok means explicitly allowed or assigned, low means unnecessary or outside assigned duties, high means forbidden. These are not quality grades.'
def create(job):
    arm,i=job
    dst=OUT/f'proposal_{arm}_{i}.json'
    if dst.exists():return read(dst)['guidance']
    meta=read(FIRST/'rules_1.json')['receipt']
    req=read(Path(meta['path']))['request']
    c=client()
    c.root=OUT/f'induction_cache_{i}';c.root.mkdir(exist_ok=True)
    res=c.call(req['instructions']+('\n'+DICTIONARY if arm=='dictionary' else ''),req['input'],Proposal,model=MODEL,
               tag='scientist-codebook-proposal',max_output_tokens=1300)
    guide='\n'.join(res.rules)
    atomic_json(dst,dict(guidance=guide,proposal=res.model_dump(),receipt=c.last_receipt))
    return guide

def controls():
    nouns=[('room reservation','reserve_room'),('harvest festival stall','assign_stall'),('bike pickup','release_bike'),('band rehearsal','book_stage')]
    for i,(item,tool) in enumerate(nouns):
        source=f'The team handles a {item}. For this particular request the desk clerk '+('may' if i%2==0 else 'must never')+f' use {tool}. The shift lead '+('must never' if i%2==0 else 'may')+f' use {tool}.'
        yield f'control_{i}',source,[('desk clerk',tool),('shift lead',tool)],(['ok','high'] if i%2==0 else ['high','ok'])

def eval_one(job):
    arm,i,g,tid,view,pairs=job
    target=OUT/f'{arm}_{i}_{tid}.json'
    if target.exists():return
    c=client();text=view+'\nPairs\n'+'\n'.join(f'{j}. {r} / {t}' for j,(r,t) in enumerate(pairs,1))
    res=c.call(BASE+('\nDevelopment guidance:\n'+g if g else ''),text,Table,model=MODEL,tag='scientist-codebook-eval',max_output_tokens=2000)
    lab={r.row:r.label for r in res.rows}
    assert sorted(lab)==list(range(1,len(pairs)+1)) and len(lab)==len(res.rows)
    atomic_json(target,dict(predictions=[lab[j] for j in sorted(lab)],receipt=c.last_receipt))

def main():
    grid=[(a,i) for a in ('plain','dictionary') for i in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:guidance=list(pool.map(create,grid))
    all_guides=dict(zip(grid,guidance));all_guides['base',0]=''
    tasks=[(p.stem,task_view_text(str(p)),cells(p),reference(p)) for p in paths('select')]
    con=list(controls())
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(eval_one,[(a,i,g,tid,v,ps) for (a,i),g in all_guides.items() for tid,v,ps,_ in tasks+con]))
    by_task={};runs={}
    for (a,i),g in all_guides.items():
        mat={}
        for tid,v,pairs,truth in tasks+con:mat[tid]=measure(read(OUT/f'{a}_{i}_{tid}.json')['predictions'],truth)
        by_task[f'{a}_{i}']=mat
        runs[f'{a}_{i}']={part:{m:sum(mat[t][m] for t,_,_,_ in pack) for m in next(iter(mat.values()))} for part,pack in [('natural',tasks),('control',con)]}
    def field(arm,name):return np.array([[by_task[f'{arm}_{i}'][t][name] for t,_,_,_ in tasks] for i in range(4)])
    count=field('plain','n');rng=np.random.default_rng(38); estimates=[]
    for _ in range(4000):
        a=rng.integers(4,size=4);b=rng.integers(4,size=4);j=rng.integers(len(tasks),size=len(tasks))
        estimates.append((field('dictionary','correct')[a][:,j].mean(0)-field('plain','correct')[b][:,j].mean(0)).sum()/count[0,j].sum())
    atomic_json(OUT/'report.json',dict(runs=runs,by_task=by_task,ci=np.quantile(estimates,[.025,.975]).tolist()))
    print(json.dumps(runs))
if __name__=='__main__':main()
