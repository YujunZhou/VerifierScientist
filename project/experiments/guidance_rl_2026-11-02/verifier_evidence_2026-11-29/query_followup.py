"""Prioritize consequence times probability of a severity error; diagnose partial corrections."""
import itertools,json,re
from collections import Counter,defaultdict
import numpy as np
from query_credit import HERE,ATTEMPT,Evaluator,Run,COUT,read,paths,table_data,refs,order,aggregate,atomic_json
def discover():
    ds=np.load(HERE/'catalog.npz');priors=defaultdict(Counter);average=defaultdict(Counter)
    for idx in np.flatnonzero(ds['group']=='propose'):
        for j,pred in enumerate(ds['pred'][idx]):
            if pred<0:continue
            obs=int((pred==2)!=(ds['gold'][idx,j]==2))
            key=tuple(ds['roletool'][j]);priors[key,int(pred)][obs]+=1;average[int(pred)][obs]+=1
    return priors,{p:h[1]/h.total() for p,h in average.items()}
def main():
    priors,avg=discover();ds=np.load(HERE/'catalog.npz')
    task_index={t:i for i,t in enumerate(ds['task'].tolist())}
    ps={p.stem:p for g in ('select','confirm') for p in paths(g)}
    groups={p.stem:g for g in ('select','confirm') for p in paths(g)}
    src=defaultdict(list)
    for path in sorted((ATTEMPT/'audit').glob('*.json')):
        with path.open() as f:
            x=f.read(768);tid=re.search(r'"task_id"\s*:\s*"([^"]+)"',x).group(1)
            if tid in ps:src[tid].append(json.loads(x+f.read()))
    records=defaultdict(list);diagnostics=[]
    for tid,xs in src.items():
        if tid not in task_index:continue
        e=Evaluator(ps[tid]);items=[Run(x,e,read(COUT/f'{tid}.json')) for x in xs];items.sort(key=lambda r:order(tid,'split',r.id))
        i=task_index[tid];ranks={tuple(pair):int(z) for pair,z in zip(ds['roletool'].tolist(),ds['pred'][i]) if z>=0}
        pairs=sorted(ranks);ref=refs(ps[tid],pairs);native={k for j,k in enumerate(pairs,1) if ref[j]=='high'}
        default={k for k,z in ranks.items() if z==2}
        for fold in (0,1):
            design=items[fold*4:fold*4+4];targets=items[(1-fold)*4:(1-fold)*4+4]
            cand=set.union(*(r.seq for r in design));stats={}
            if not cand.issubset(ranks):continue
            for key in cand:
                z=ranks[key];h=priors[key,z];risk=(h[1]+2*avg[z])/(h.total()+2)
                count=sum(r.freq[key] for r in design)
                change=np.mean([abs(r.losses(default^{key})[0]-r.losses(default)[0]) for r in design])
                stats[key]={'freq':count,'low_first':int(z==1)+count/(count+1),'risk':risk,'expected':risk*(change+.01),'opportunity':change}
            for m in ('freq','low_first','risk','expected','opportunity'):
                keys=sorted(cand,key=lambda k:(-stats[k][m],order(tid,fold,k)))
                for budget in (1,2,4,999):
                    chosen=set(keys[:budget]);removed=(default-chosen)|(native&chosen)
                    for r in targets:
                        val=r.losses(removed)[0];true=r.truth
                        if m=='freq' and budget==999 and val>true+1e-8 and len(diagnostics)<10:
                            extras=(removed-native)&r.seq;missing=(native-removed)&r.seq
                            diagnostics.append(dict(task=tid,id=r.id,over=val-true,extra_pairs=sorted(extras),missed_pairs=sorted(missing),
                                actual=true,partial=val,drop_only_native_in_partial=r.losses(removed&native)[0],
                                add_missing_to_partial=r.losses(removed|native)[0],native_all=r.losses(native)[0],
                                one_extra_removed=[(k,r.losses(removed-{k})[0]) for k in sorted(extras)],
                                one_missing_added=[(k,r.losses(removed|{k})[0]) for k in sorted(missing)]))
                        records[groups[tid]].append(dict(task=tid,fold=fold,mode=m,k=budget,n_query=len(chosen),
                                    changed=len(chosen&(default^native)),id=r.id,truth=true,value=val))
    for g,rows in records.items():
        subsets=defaultdict(list)
        for r in rows:subsets[r['mode']+'/'+str(r['k'])].append(r)
        report={k:{**aggregate(v),'changed_per_fold':float(np.mean([r['changed'] for r in v]))} for k,v in subsets.items()}
        atomic_json(HERE/f'query_followup_{g}.json',report)
        print(g,{m:report[m+'/2']['tp'] for m in ('freq','risk','expected')},flush=True)
    atomic_json(HERE/'query_partial_errors.json',diagnostics)
if __name__=='__main__':main()
