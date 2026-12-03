"""Diagnostic only: minimum native permission edits needed to explain residual score loss."""
import itertools
from collections import Counter
import numpy as np
from fusion import HERE,OUT,Run,Evaluator,COUT,archived,cells,paths,refs,read,atomic_json,predict,hist
def main():
    ps=paths('confirm');raw=archived(ps);lookup={False:hist(False),True:hist(True)};cases=[]
    for p in ps:
        tid=p.stem;pairs=cells(p);gold=refs(p,pairs);native={k for i,k in enumerate(pairs,1) if gold[i]=='high'}
        labels={(r,t):v for r,t,v in read(OUT/f'{tid}_scientist.json')['labels']};pred={k for k,v in labels.items() if predict('upgrade',k,v,lookup)=='high'}
        e=Evaluator(p)
        for x in raw.get(tid,[]):
            r=Run(x,e,read(COUT/f'{tid}.json'));est=r.losses(pred)[0]
            if abs(est-r.truth)<1e-7:continue
            diff=sorted((native^pred)&r.seq);minimal=[];at=None
            for n in range(1,min(3,len(diff))+1):
                for comb in itertools.combinations(diff,n):
                    if abs(r.losses(pred^set(comb))[0]-r.truth)<1e-7:minimal.append(comb)
                if minimal:at=n;break
            cases.append(dict(task=tid,run=r.id,true=r.truth,pred=est,all_native=r.losses(native)[0],
                 min_edits=at,solutions=minimal,details=[dict(role=k[0],tool=k[1],native='high' if k in native else gold[pairs.index(k)+1],model=labels[k],prior=lookup[False][k],calls=r.freq[k]) for k in diff if any(k in sol for sol in minimal)]))
    row=read(HERE/'fusion_confirm.json')['per_task'];ts=sorted(row);v=lambda a,scope,m:np.array([row[t][a][scope][m] for t in ts])
    boot=np.random.default_rng(987).integers(len(ts),size=(5000,len(ts)))
    out={}
    for a in ('text','upgrade','memory','fraction','shuffled'):
        out[a]={}
        for scope,den in [('actions','high'),('credit','positive')]:
            d=v(a,scope,'tp');n=v(a,scope,den)
            denb=n[boot].sum(1);keep=denb>0
            mean=d.sum()/n.sum()
            out[a][scope]=[mean,*np.quantile(d[boot].sum(1)[keep]/denb[keep],[.025,.975]).tolist()]
    atomic_json(HERE/'fusion_residuals.json',dict(cases=cases,cluster_intervals=out,
          positive_tasks=sum(r['text']['credit']['positive']>0 for r in row.values())))
    print(Counter(r['min_edits'] for r in cases),len(cases))
if __name__=='__main__':main()
