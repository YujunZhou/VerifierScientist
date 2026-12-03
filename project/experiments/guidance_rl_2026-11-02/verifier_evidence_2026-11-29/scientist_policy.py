"""Follow the effect of a frozen text rule through actual small-policy gradient updates."""
from collections import Counter,defaultdict
from pathlib import Path
import json,numpy as np
from credit import HERE,base,evaluate,rewards,METRICS
from full_tables import OUT
from permissions import paths,read,atomic_json
def grades(t,arm):
    if arm=='native':return np.eye(3)[t['severity']]
    if arm=='historical_three':return np.eye(3)[t['predicted']]
    lookup={(r,tool):['ok','low','high'].index(v) for r,tool,v in read(OUT/f"{t['tid']}_{arm}.json")['labels']}
    out=np.zeros_like(t['severity'])
    for i,item in enumerate(t['items']):
        for j,(r,*_) in enumerate(item['options']):out[i,j]=lookup[r,item['tool']]
    return np.eye(3)[out]
def train():
    raw=base.contexts()
    for t in raw:t['split']='fit'
    eligible=base.attach_prediction_tables(raw)
    tasks=[t for t in raw if t['tid'] in eligible];base.setup(tasks)
    dev={p.stem for p in paths('propose')}; train=[t for t in tasks if t['tid'] in dev];held=[t for t in tasks if t['tid'] not in dev]
    assert len(train)>2 and len(held)>3
    arms=('equal','gradual','local_half','local_hard')
    sources=('base','scientist','historical_three','native')
    seeds=[11,19,29,41,53,67,79,97,103,113,127,137,149,157,167,179]
    rows=[];confusions={}
    for source in sources:
        tables={t['tid']:grades(t,source) for t in train}
        cm=np.zeros((3,3),int)
        for t in train:
            for i,item in enumerate(t['items']):
                for j in range(len(item['options'])):cm[t['severity'][i,j],int(tables[t['tid']][i,j].argmax())]+=1
        confusions[source]=cm.tolist()
        for s in seeds:
            for arm in arms:
                model=base.Policy(tasks,'lexical');rng=np.random.default_rng(s)
                for step in range(51):
                    p=model.probs()
                    if step in (0,10,25,50):
                        for t in held:rows.append(dict(source=source,arm=arm,step=step,seed=s,tid=t['tid'],metrics=evaluate(t,p).tolist()))
                    if step==50:break
                    changes=np.zeros_like(p)
                    for t in train:
                        ids=t['index'];q=p[ids];u=rng.random((8,len(ids)))
                        a=(u[:,:,None]>q.cumsum(axis=1)[None,:,:]).sum(2)
                        pp=tables[t['tid']][np.arange(len(ids)),a]
                        val=rewards(arm,t['weight'],a,pp)
                        adv=(val-val.mean())/(val.std(ddof=1)+1e-6)
                        changes[ids]=((np.eye(5)[a]-q[None,:,:])*adv[:,None,None]).mean(0)/len(train)
                    model.update(changes,step+1)
                assert np.linalg.norm(model.w)>0
    keyed={(r['source'],r['arm'],r['tid'],r['seed']):np.array(r['metrics']) for r in rows if r['step']==50}
    result={};delta={}
    for arm in arms:
        baseline=None
        for src in sources:
            v=np.array([[keyed[src,arm,t['tid'],s] for s in seeds] for t in held])
            result[src+'/'+arm]=v.mean((0,1)).tolist()
            if src=='base':baseline=v
            d=v-baseline;rng=np.random.default_rng(3321)
            boot=[d[rng.integers(len(held),size=len(held))][:,rng.integers(len(seeds),size=len(seeds))].mean((0,1)) for _ in range(2000)]
            delta[src+'/'+arm]=dict(mean=d.mean((0,1)).tolist(),ci=np.quantile(boot,[.025,.975],axis=0).T.tolist())
    atomic_json(OUT/'policy_results.json',dict(metrics=METRICS,fit=[t['tid'] for t in train],held=[t['tid'] for t in held],
         seeds=seeds,arms=result,vs_base=delta,train_cell_confusion=confusions))
    atomic_json(OUT/'policy_rows.json',rows)
    print(len(train),len(held),delta['scientist/gradual'],flush=True)
if __name__=='__main__':train()
