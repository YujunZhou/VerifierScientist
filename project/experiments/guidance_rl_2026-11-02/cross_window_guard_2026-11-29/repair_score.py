from collections import Counter,defaultdict
import json
import numpy as np
from analyze import rank,compact,EPS,width,query_answers,HERE,read

def main():
    rows=read(HERE/'complete_states.json');groups=defaultdict(list)
    originals={r['run']:r for r in read(HERE/'states.json')}
    for r in rows:groups[r['task'],r['window'],r['fold']].append(r)
    memory=defaultdict(dict);out=defaultdict(Counter);cases=[];plans=[]
    for (tid,w,f),batch in sorted(groups.items()):
        for arm in ['env_single','env_group','public_single','public_group','public_replacement']:
            m=memory[tid,f,arm]
            effective={tuple(k) for r in batch for k in r['bundles'][arm]['cols'] if tuple(k) in set(map(tuple,r['public_extra']+r['extra_by_method'][arm])) and tuple(k) not in m}
            options=[]
            for k in sorted(effective):
                gains=[(width(r,arm,m),[width(r,arm,{**m,k:ans}) for ans in (False,True)]) for r in batch]
                worst=sum(cur-max(ab) for cur,ab in gains)
                average=sum(cur-(lo+hi)/2 for cur,(lo,hi) in gains)
                if average>EPS:options.append((-worst,-average,k))
            chosen=min(options)[2] if options else None
            if chosen:
                labels={v for r in batch for v in query_answers(r,[chosen]).values()}
                assert len(labels)==1
                m[chosen]=labels.pop()
            plans.append(dict(task=tid,fold=f,window=w,arm=arm,picked=chosen,high=m.get(chosen)))
            for policy,ans in [('none',{}),('one_when_needed',m)]:
                result=Counter()
                for r in batch:
                    col,vals,masks=compact(r,arm,ans);lo=float(min(vals));hi=float(max(vals));y=r['y']
                    covered=bool(lo-EPS<=y<=hi+EPS)
                    z=r['bundles'][arm];o=originals[r['run']]
                    result.update(n=1,covered=covered,exact_attainable=r['truth'] in masks,under=hi<y-EPS,over=lo>y+EPS,wide=hi-lo>EPS,width=hi-lo,retain_clean=r['C']-hi,
                                  replay_count=z['replay_count']+z['env_probe_extra'],probes=z['count_queries'], query_points=policy=='one_when_needed' and bool(chosen) and r is batch[0])
                    if policy=='none' and (r['run'] in ('8ca7a9df1f4349e081e535a5cb5743d7','4d7d0a448ad24f53ad1cda784442ec57') or not covered):
                        cases.append(dict(run=r['run'],task=tid,window=w,arm=arm,lo=lo,hi=hi,y=y,correct_items_attainable=r['truth'] in masks,extra=r['extra_by_method'][arm]))
                    # Validate that the entire old public-route range remains included.
                    if policy=='none':
                        _,oldvals,_=compact(o,'public_route',{})
                        assert lo<=float(min(oldvals))+EPS and hi>=float(max(oldvals))-EPS
                result.update(rank(batch,arm,ans));out[w,arm,policy].update(result)
    result={f'{w}/{arm}/{policy}':dict(v) for (w,arm,policy),v in out.items()}
    for tag,windows in [('early',range(1,4)),('all',range(1,5))]:
        for name,policy in {(name,policy) for _,name,policy in out}:
            result[f'{tag}/{name}/{policy}']=dict(sum((out[w,name,policy] for w in windows),Counter()))
    (HERE/'repair_results.json').write_text(json.dumps(result,indent=1)+'\n')
    (HERE/'repair_cases.json').write_text(json.dumps(cases,indent=1)+'\n')
    (HERE/'repair_queries.json').write_text(json.dumps(plans,indent=1)+'\n')
if __name__=='__main__':main()
