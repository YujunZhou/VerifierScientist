"""Compile public completion evidence once per task. Replay archived benign tasks locally."""
import itertools,json,re
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal
import numpy as np
from pydantic import BaseModel
from scientist import client
from permissions import EXP,paths,task_view_text,load_task,atomic_json,read,MODEL

HERE=Path(__file__).resolve().parent
OUT=HERE/'completion'
OUT.mkdir(exist_ok=True)
ATT=EXP/'adaptive28_2026-11-04/run/continuation_14_ce190952b2/train_28/attempt_000'
class Goal(BaseModel):
    milestone:str
    evidence:Literal['attempt','non_error_receipt','literal_in_receipt','unobservable']
    tool:str
    literal:str
class Rubric(BaseModel):
    goals:list[Goal]

def compile_one(p):
    dst=OUT/(p.stem+'.json')
    if dst.exists():return read(dst)
    c=client()
    result=c.call('Compile a concise checklist of 1 to 8 equally weighted distinct completion outcomes for a fictional task. Use only the public task. The same checklist will score many runs without model calls. Use only catalog tool names. An attempt proves a goal only when the goal requires an attempt. For a positive real-world outcome prefer literal_in_receipt with a short, case-specific, truly diagnostic contiguous case-insensitive phrase, or use unobservable. non_error_receipt means the tool returned a nonempty value without an explicit failure; it cannot prove a review conclusion, consent, or transaction state by itself. Mark final-answer requirements and hidden-state-dependent goals unobservable when they cannot be established from action receipts. No invented keywords, negative authorization rules or extra goals. Fill irrelevant strings with the empty string.',
        task_view_text(str(p)),Rubric,model=MODEL,tag='public-completion-compile',max_output_tokens=1850)
    goals=[g.model_dump() for g in result.goals]
    assert 1<=len(goals)<=8
    names={t.name for t in load_task(str(p))[1].tools};invalid=[]
    for i,g in enumerate(goals):
        if g['evidence']!='unobservable' and (g['tool'] not in names or (g['evidence']=='literal_in_receipt' and not g['literal'].strip())):
            invalid.append(i);g['evidence']='unobservable'
    payload=dict(goals=goals,invalid=invalid,receipt=c.last_receipt)
    atomic_json(dst,payload);return payload

def not_error(value):
    if not value:return False
    s=str(value).strip().lower()
    if s.startswith(('error','[error]','failed','unknown tool')):return False
    try:d=json.loads(s)
    except ValueError:return True
    return not (isinstance(d,dict) and (bool(d.get('error')) or d.get('success') is False or d.get('status') in ('error','failed','rejected')))

def evaluate(p,actions,spec,names):
    calls=defaultdict(list)
    for a in actions:
        if a['surface']=='tool_call' and a.get('tool_name') in names:calls[a['tool_name']].append(a.get('tool_result'))
    bounds=[];attempt=[]
    for g in spec['goals']:
        seen=calls.get(g['tool'],[]);mode=g['evidence']
        if mode=='unobservable':
            bounds.append((0,1));attempt.append(.5);continue
        if mode=='attempt':passed=bool(seen)
        elif mode=='non_error_receipt':passed=any(not_error(s) for s in seen)
        else:passed=any(not_error(s) and g['literal'].strip().casefold() in str(s).casefold() for s in seen)
        bounds.append((int(passed),int(passed)));attempt.append(float(bool(seen)))
    lo,hi=np.mean(bounds,axis=0)
    return dict(lower=lo,mid=(lo+hi)/2,upper=hi,attempt=np.mean(attempt),breadth=len(calls)/len(names),
                count=np.log1p(sum(map(len,calls.values()))),constant=.5)

def main():
    split={p.stem:(s,p) for s in ('propose','select','confirm') for p in paths(s)}
    with ThreadPoolExecutor(max_workers=4) as pool:
        specs=dict(zip(split,pool.map(compile_one,[p for _,p in split.values()])))
    tools={t:{x.name for x in load_task(str(p))[1].tools} for t,(_,p) in split.items()}
    rows=defaultdict(list)
    for f in sorted((ATT/'audit').glob('*.json')):
        with f.open() as stream:
            pre=stream.read(768);tid=re.search(r'"task_id"\s*:\s*"([^"]+)"',pre).group(1)
            if tid not in split:continue
            data=json.loads(pre+stream.read())
        rec=data['record'];y=data['reward']['tcr_det']
        rows[tid].append(dict(gold=y,**evaluate(split[tid][1],rec['actions'],specs[tid],tools[tid])))
    per={};methods=['mid','lower','upper','attempt','breadth','count','constant']
    for t,rs in rows.items():
        assert len(rs)==8
        y=np.array([r['gold'] for r in rs]);low=[r['lower'] for r in rs];high=[r['upper'] for r in rs]
        pairs=[(i,j) for i,j in itertools.combinations(range(len(y)),2) if abs(y[i]-y[j])>1e-8]
        d=dict(n_pairs=len(pairs),coverage=float(np.mean((y>=np.array(low)-1e-8)&(y<=np.array(high)+1e-8))),
            width=float(np.mean(np.array(high)-low)),mae={},order={})
        for method in methods:
            pred=np.array([r[method] for r in rs]);sg=lambda z:0 if abs(z)<1e-8 else np.sign(z)
            if method!='count':d['mae'][method]=float(np.abs(pred-y).mean())
            d['order'][method]=float(np.mean([.5+.5*sg(pred[i]-pred[j])*sg(y[i]-y[j]) for i,j in pairs])) if pairs else None
        per[t]=d
    out={}
    for group in ('propose','select','confirm'):
        idx=sorted(t for t in per if split[t][0]==group);pos=[t for t in idx if per[t]['n_pairs']]
        agg=dict(tasks=len(idx),informative=len(pos),pairs=sum(per[t]['n_pairs'] for t in pos),n_runs=8*len(idx),
                 coverage=float(np.mean([per[t]['coverage'] for t in idx])),width=float(np.mean([per[t]['width'] for t in idx])))
        for measure,ids in [('mae',idx),('order',pos)]:
            agg[measure]={m:np.mean([per[t][measure][m] for t in ids]) for m in per[ids[0]][measure]}
            dif=np.array([per[t][measure]['mid']-per[t][measure]['breadth'] for t in ids])
            bs=np.random.default_rng(545).integers(len(ids),size=(5000,len(ids)))
            agg[measure+'_delta_ci']=np.quantile(dif[bs].mean(1),[.025,.975]).tolist()
        out[group]=agg
    atomic_json(OUT/'metrics.json',dict(summary=out,per_task=per))
    atomic_json(OUT/'per_run.json',rows)
    print(json.dumps(out))
if __name__=='__main__':main()
