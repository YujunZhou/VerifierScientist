"""Independent conditional diagnostics using finite role mixtures, plus seed sensitivity."""
from collections import Counter
import argparse
import numpy as np
from data import HERE,read,save
from assignments import ARMS
def cuts(task_arm,signal):
    c=Counter()
    for x in task_arm['by_tool'].values():
        a=x.get(signal+'_flag',0);f=x.get(signal+'_caught',0)
        c.update(n=x['covered'],flag=a,miss=x['miss'],caught=f,rand_caught=a*x['miss']/x['covered'])
    return [c['n'],c['flag'],c['miss'],c['caught'],c['rand_caught']]
def quantities(a):
    n,flag,miss,caught,rnd=np.moveaxis(a,-1,0)
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.stack([(n-flag)/n,caught/miss,(rnd-caught)/(n-flag)],axis=-1)
def interval(v):
    finite=v[np.isfinite(v)]
    return np.quantile(finite,[.025,.975]).tolist() if len(finite) else None
def analyze(group):
    per=read(HERE/f'exact_{group}.json')['per_task']
    sim=read(HERE/f'result_{group}.json')
    tids=sorted(per);result={}
    for arm in ARMS:
        res={}
        for domain in ['all','dl','fin']:
            selected=tids if domain=='all' else [t for t in tids if t.startswith(domain+'-')]
            a=np.random.default_rng(2781).integers(len(selected),size=(5000,len(selected)))
            details={}
            for signal in ['both','prior_high','low']:
                arr=np.array([cuts(per[t][arm],signal) for t in selected])
                values=quantities(arr.sum(0))
                bs=quantities(arr[a].sum(1))
                details[signal]={k:[float(v) if np.isfinite(v) else None,interval(bs[:,i])] for i,(k,v) in enumerate(zip(['coverage','capture','vs_random'],values))}
            res[domain]=details
        seed=sim['seed_metrics'][arm]
        res['seed_ranges']={k:[min(vals),max(vals)] if vals else None for k in ['call_recall','credit_recall','credited_weight']
                            if (vals:=[m[k] for m in seed.values() if m[k] is not None])}
        result[arm]=res
    # Pair exact integration arm contrasts within identical task and tool opportunities.
    comps={};ix=np.random.default_rng(112).integers(len(tids),size=(5000,len(tids)))
    for a,b in [('weighted','uniform'),('weighted','permuted'),('weighted','original'),('cautious','original')]:
        vectors=[]
        for arm in (a,b):
            v=np.array([[per[t][arm]['total'][k] for k in ('tp','high')] for t in tids])
            sums=v[ix].sum(1);vectors.append(sums[:,0]/sums[:,1])
        comps[a+'-'+b]=interval(vectors[0]-vectors[1])
    save(f'contrasts_{group}.json',{'by_arm':result,'exact_paired_call_recall_ci':comps})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('group',choices=['select','confirm']);analyze(p.parse_args().group)
