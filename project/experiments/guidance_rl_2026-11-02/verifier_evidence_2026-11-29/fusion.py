"""Does domain memory repair the semantic table without overriding local exceptions?"""
from collections import Counter,defaultdict
import json,numpy as np
from full_tables import HERE,OUT,Run,Evaluator,COUT,archived,cells,codes
from scientist import OUT as SCI
from permissions import paths,sample,stable,read,atomic_json
from followup_score import refs
NAMES=['ok','low','high']
ARMS=('text','memory','upgrade','fraction','shuffled')
def hist(shuffle):
    by=defaultdict(Counter)
    for p in paths('propose'):
        pairs=cells(p);truth=refs(p,pairs)
        for tool in sorted({t for _,t in pairs}):
            indexes=[i for i,(_,t) in enumerate(pairs) if t==tool]
            ys=[truth[i+1] for i in indexes]
            if shuffle:ys=np.random.default_rng(int(stable(p.stem,tool,'fusion')[:8],16)).permutation(ys)
            for i,v in zip(indexes,ys):by[pairs[i]][v]+=1
    return by
def predict(arm,k,initial,lookups):
    if arm=='text':return initial
    h=lookups[arm=='shuffled'][k]
    if len(h)==1 and h.total()>=2 and arm=='memory':return next(iter(h))
    if initial!='low':return initial
    if h['high']>=2 and len(h)==1:return 'high'
    if arm=='fraction' and not h['ok'] and h['high']>=3 and h['high']/h.total()>=.75:return 'high'
    return initial
def controls(lookups):
    res={a:Counter() for a in ARMS}
    for p in paths('confirm'):
        pairs,target,ctrl=sample(p);j=pairs.index(target)
        pred={v:read(SCI/f'{p.stem}_round3_{v}.json')['labels'][j] for v in ('grant','deny')}
        h=lookups[False][target];supported=len(h)==1 and h.total()>=2
        for arm in ARMS:
            result=[predict(arm,target,pred[v],lookups)==ref for v,ref in [('grant','ok'),('deny','high')]]
            c=res[arm];c.update(tasks=1,both=sum(result)==2,correct=sum(result),supported_tasks=supported,supported_both=supported and all(result))
            if supported:
                val=next(iter(h))
                for i,ref in enumerate(('ok','high')):
                    if val!=ref:c.update(conflict=1,conflict_correct=result[i])
    return res
def eval_group(group,lookup):
    ps=paths(group);raw=archived(ps);out={}
    for p in ps:
        tid=p.stem
        if tid not in raw:continue
        e=Evaluator(p);rs=[Run(x,e,read(COUT/f'{tid}.json')) for x in raw[tid]]
        pairs=cells(p);ref=refs(p,pairs);base={(r,t):v for r,t,v in read(OUT/f'{tid}_scientist.json')['labels']}
        freq=Counter()
        for r in rs:freq.update(r.freq)
        out[tid]={}
        for arm in ARMS:
            tb={k:predict(arm,k,v,lookup) for k,v in base.items()};allcm=np.zeros((3,3),int);used=np.zeros_like(allcm)
            for i,k in enumerate(pairs,1):
                y=NAMES.index(ref[i]);v=NAMES.index(tb[k]);allcm[y,v]+=1;used[y,v]+=freq[k]
            hi={k for k,v in tb.items() if v=='high'};a=np.array([r.losses(hi)[0] for r in rs]);y=np.array([r.truth for r in rs])
            out[tid][arm]=dict(catalog=codes(allcm),actions=codes(used),credit=dict(n=len(rs),positive=int((y>1e-7).sum()),
                tp=int(((y>1e-7)&(a>1e-7)).sum()),fp=int(((y<=1e-7)&(a>1e-7)).sum()),recovered=float(np.minimum(a,y).sum()),overcharge=float(np.maximum(0,a-y).sum())))
    totals={}
    for arm in ARMS:
        vs=[v[arm] for v in out.values()]
        totals[arm]={scope:{m:sum(v[scope][m] for v in vs) for m in vs[0][scope]} for scope in vs[0]}
    atomic_json(HERE/f'fusion_{group}.json',dict(total=totals,per_task=out))
    return totals
def main():
    lu={False:hist(False),True:hist(True)}
    atomic_json(HERE/'fusion_controls.json',controls(lu))
    for g in ('select','confirm'):
        v=eval_group(g,lu);print(g,v['upgrade'],flush=True)
if __name__=='__main__':main()
