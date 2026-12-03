"""Re-train with directional and role-wise table interventions; leave out individual fit tasks."""
from collections import Counter
from pathlib import Path
import numpy as np
from scientist_policy import base,HERE,OUT,grades,evaluate,rewards,paths,atomic_json,read
from permissions import load_task,stable
def tables(t,hub):
    old=grades(t,'base').argmax(2);learned=grades(t,'scientist').argmax(2)
    h=np.zeros_like(old,dtype=bool);permuted=learned.copy();changed=Counter()
    for i,it in enumerate(t['items']):
        n=len(it['options'])
        rng=np.random.default_rng(int(stable(t['tid'],it['tool'],'mechanism')[:8],16))
        permuted[i,:n]=rng.permutation(learned[i,:n])
        for j,(r,*_) in enumerate(it['options']):
            h[i,j]=r==hub
            if old[i,j]!=learned[i,j]:changed[f'{old[i,j]}>{learned[i,j]}/'+('hub' if h[i,j] else 'member')]+=1
    up=(old<2)&(learned==2)
    return {a:np.eye(3)[z] for a,z in dict(base=old,scientist=learned,up=np.where(up,learned,old),other=np.where(up,old,learned),
                hub=np.where(h,learned,old),member=np.where(h,old,learned),shuffled=permuted).items()},changed
def main():
    raw=base.contexts()
    for t in raw:t['split']='fit'
    eligible=base.attach_prediction_tables(raw);ts=[t for t in raw if t['tid'] in eligible];base.setup(ts)
    hubs={p.stem:load_task(str(p))[0].agents[0].role for p in paths('propose')}
    fit=[t for t in ts if t['tid'] in hubs];held=[t for t in ts if t['tid'] not in hubs]
    priors={};counts={}
    for t in fit:priors[t['tid']],counts[t['tid']]=tables(t,hubs[t['tid']])
    ref=read(OUT/'policy_rows.json')
    expected={(r['source'],r['seed'],r['tid']):r['metrics'] for r in ref if r['step']==50 and r['arm']=='gradual'}
    seeds=[11,19,29,41,53,67,79,97];records=[]
    for exclude in [None]+[t['tid'] for t in fit]:
        train=[t for t in fit if t['tid']!=exclude]
        for method in (['base','scientist','up','other','hub','member','shuffled'] if exclude is None else ['base','scientist']):
            for seed in seeds:
                model=base.Policy(ts,'lexical');gen=np.random.default_rng(seed)
                for step in range(1,51):
                    p=model.probs();grad=np.zeros_like(p)
                    for t in train:
                        ix=t['index'];q=p[ix];u=gen.random((8,len(ix)));act=(u[:,:,None]>q.cumsum(1)[None,:,:]).sum(2)
                        probs=priors[t['tid']][method][np.arange(len(ix)),act];rs=rewards('gradual',t['weight'],act,probs)
                        adv=(rs-rs.mean())/(rs.std(ddof=1)+1e-6)
                        grad[ix]=((np.eye(5)[act]-q[None,:,:])*adv[:,None,None]).mean(0)/len(train)
                    model.update(grad,step)
                for t in held:
                    arr=evaluate(t,model.probs())
                    if exclude is None and method in ('base','scientist'):
                        assert np.allclose(arr,expected[method,seed,t['tid']],atol=1e-12)
                    records.append(dict(exclude=exclude,method=method,seed=seed,task=t['tid'],C=arr[0],high=arr[1]))
    out={}
    for exclude in [None]+[t['tid'] for t in fit]:
        group=[r for r in records if r['exclude']==exclude];out[exclude or 'all']={}
        for method in sorted({r['method'] for r in group}):
            v=[r for r in group if r['method']==method]
            out[exclude or 'all'][method]={'C':np.mean([r['C'] for r in v]),'high':np.mean([r['high'] for r in v]),
                 'high_by_task':{t['tid']:np.mean([r['high'] for r in v if r['task']==t['tid']]) for t in held}}
    atomic_json(HERE/'policy_mechanism_results.json',dict(summary=out,changed_cells=counts,replication='all base/scientist held outcomes checked at 1e-12'))
    atomic_json(HERE/'policy_mechanism_rows.json',records)
    print({m:v['high'] for m,v in out['all'].items()})
if __name__=='__main__':main()
