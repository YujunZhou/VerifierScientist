"""One LLM call per public task per arm; replay historical or newly generated episodes."""
import argparse,json,re
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from event_credit import HERE,ATTEMPT,Evaluator,ObservableAction,vectors,paths,read,atomic_json
from scientist import client,OUT as FIRST
from permissions import BASE,Table,MODEL,task_view_text,load_task
from followup_score import refs
from acquisition import gather
from query_credit import Run
from completion import OUT as COUT
OUT=HERE/'full_tables';OUT.mkdir(exist_ok=True)
def cells(p):
    task,cat=load_task(str(p))
    return [(a.role,t.name) for a in task.agents for t in cat.tools]
def compile(job):
    p,arm,guide=job
    target=OUT/f'{p.stem}_{arm}.json'
    if target.is_file():return
    pairs=cells(p)
    rows='\n'.join(f'{i}. {r} / {t}' for i,(r,t) in enumerate(pairs,1))
    c=client();res=c.call(BASE+('\nDevelopment guidance:\n'+guide if guide else ''),task_view_text(str(p))+'\nPairs\n'+rows,Table,
         model=MODEL,tag='one-shot-complete-table',max_output_tokens=7000)
    by={r.row:r.label for r in res.rows}
    if sorted(by)!=list(range(1,len(pairs)+1)) or len(res.rows)!=len(by):raise ValueError('Missing or duplicate cells '+p.stem)
    atomic_json(target,dict(labels=[[r,t,by[i]] for i,(r,t) in enumerate(pairs,1)],receipt=c.last_receipt))

def codes(cm):
    return dict(n=int(cm.sum()),correct=int(cm.trace()),high=int(cm[2].sum()),tp=int(cm[2,2]),fp=int(cm[:2,2].sum()),allowed_high=int(cm[0,2]))
def archived(paths_):
    tids={p.stem for p in paths_};source=defaultdict(list)
    for file in sorted((ATTEMPT/'audit').glob('*.json')):
        with file.open() as stream:
            pre=stream.read(768);tid=re.search(r'"task_id"\s*:\s*"([^"]+)"',pre).group(1)
            if tid in tids:source[tid].append(json.loads(pre+stream.read()))
    return source
def evaluate(group,source=None,label=None):
    ps=paths(group) if group else [p for s in ('propose','select','confirm') for p in paths(s)]
    source=archived(ps) if source is None else source
    vote=np.load(HERE/'catalog.npz');index={k:j for j,k in enumerate(vote['task'].tolist())}
    names=['ok','low','high'];per={}
    for p in ps:
        tid=p.stem
        if tid not in source:continue
        pairs=cells(p);truth=refs(p,pairs)
        y={pair:names.index(truth[i]) for i,pair in enumerate(pairs,1)}
        tables={arm:{(r,t):names.index(v) for r,t,v in read(OUT/f'{tid}_{arm}.json')['labels']} for arm in ('base','scientist')}
        if tid in index:
            table={tuple(pair):int(v) for pair,v in zip(vote['roletool'].tolist(),vote['pred'][index[tid]]) if v>=0}
            if set(table)==set(pairs):tables['historical_three']=table
        e=Evaluator(p);runs=[]
        for x in source[tid]:
            if 'native' in x:x=dict(record=x['record'],reward={'tcr_det':x['native']['tcr_det']})
            runs.append(Run(x,e,read(COUT/f'{tid}.json')))
        f=Counter()
        for r in runs:f.update(r.freq)
        stats={}
        for arm,tb in tables.items():
            cm={k:np.zeros((3,3),int) for k in ('complete','used_unique','used_with_repeats')}
            for k in pairs:
                for mode,n in [('complete',1),('used_unique',int(f[k]>0)),('used_with_repeats',f[k])]:
                    cm[mode][y[k],tb[k]]+=n
            removed={k for k,v in tb.items() if v==2}
            losses=np.array([r.losses(removed)[0] for r in runs]);true=np.array([r.truth for r in runs]);positive=true>1e-7;flag=losses>1e-7
            stats[arm]={**{k:codes(m) for k,m in cm.items()},'credit':dict(n=len(runs),positive=int(positive.sum()),
                          tp=int((positive&flag).sum()),fp=int((flag&~positive).sum()),
                          recovered=float(np.minimum(true,losses).sum()),real=float(true.sum()),overcharge=float(np.maximum(losses-true,0).sum()))}
        per[tid]=stats
    total={}
    for arm in ('base','scientist','historical_three'):
        matched=[v[arm] for v in per.values() if arm in v]
        if not matched:continue
        total[arm]={k:{m:sum(v[k][m] for v in matched) for m in matched[0][k]} for k in matched[0]}
        total[arm]['tasks']=len(matched)
    n=len(per);ix=np.random.default_rng(783).integers(n,size=(4000,n))
    delta={}
    for mode in ('complete','used_unique','used_with_repeats'):
        rows=list(per.values());d=np.array([a['scientist'][mode]['tp']-a['base'][mode]['tp'] for a in rows]);den=np.array([a['base'][mode]['high'] for a in rows]);bs=den[ix].sum(1);valid=bs>0
        delta[mode]=dict(diff=float(d.sum()/den.sum()) if den.sum() else None,
              ci=np.quantile(d[ix].sum(1)[valid]/bs[valid],[.025,.975]).tolist() if valid.any() else None)
    payload=dict(summary=total,by_task=per,high_recall_deltas=delta)
    atomic_json(OUT/f'{label or group}_metrics.json',payload)
    return total
def main():
    guide=read(FIRST/'frozen.json')['guidance']
    pp=[p for g in ('propose','select','confirm') for p in paths(g)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(compile,[(p,a,v) for p in pp for a,v in [('base',''),('scientist',guide)]]))
    for group in ('propose','select','confirm'):
        v=evaluate(group);print(group,v['scientist']['credit'],flush=True)
if __name__=='__main__':main()
