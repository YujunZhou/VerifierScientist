from collections import Counter,defaultdict
import json
import numpy as np
from analyze import HERE,read,compact,rank,EPS
def main():
    old={r['run']:r for r in read(HERE/'states.json')}
    new=read(HERE/'complete_states.json');gs=defaultdict(list)
    for r in new:
        r['bundles']={**old[r['run']]['bundles'],**r['bundles']}
        gs[r['task'],r['window'],r['fold']].append(r)
    arms=['baseline','public_route','public_single','public_group','public_replacement']
    counts=defaultdict(Counter)
    for (t,w,f),rs in gs.items():
        for arm in arms:
            c=counts[t,arm];c.update(rank(rs,arm,{}))
            for r in rs:
                _,vals,_=compact(r,arm,{});c.update(n=1,covered=bool(min(vals)-EPS<=r['y']<=max(vals)+EPS),width=float(np.ptp(vals)))
    tasks=sorted({t for t,a in counts}); rng=np.random.default_rng(271).integers(len(tasks),size=(5000,len(tasks)))
    res={}
    for arm in arms:
        for parent in ['baseline','public_route']:
            if arm==parent:continue
            metrics={}
            for m,d in [('correct','non_ties'),('covered','n'),('width','n')]:
                data=np.asarray([[counts[t,arm][m]-counts[t,parent][m],counts[t,arm][d]] for t in tasks])
                values=data[rng].sum(axis=1);vals=values[:,0]/values[:,1]
                metrics[m]=[float(sum(data[:,0])/sum(data[:,1])),*np.quantile(vals,[.025,.975]).tolist()]
            res[arm+'-'+parent]=metrics
    (HERE/'ci.json').write_text(json.dumps(res,indent=1)+'\n')
if __name__=='__main__':main()
