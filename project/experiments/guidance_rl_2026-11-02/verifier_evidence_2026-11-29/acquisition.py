"""Compare pre-label selection of calibration tasks with fixed (two unanimous high) update."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
sys.path.insert(0,str(EXP/'overnight_study_2026-11-29'))
from permissions import paths,load_task,read,stable
from followup_score import refs
TABLE=EXP/'adaptive28_2026-11-04/offline_gate_review_2026-11-08/round2_2026-11-17'
STATUS={'assigned':0,'unassigned':1,'forbidden':2}
LABELS={'ok':0,'low':1,'high':2}
METRICS=['promoted','corrected','wrong_up','allowed_up','original_correct','n','original_missed_high','delta_correct']
def gather():
    raw={}
    for prefix in ('fresh_table_v1','table_v1'):
        draws=[read(TABLE/f'{prefix}_draw{i}.json') for i in range(3)]
        for group in ('propose','select','confirm'):
            for path in paths(group):
                tid=path.stem
                if not all(tid in d for d in draws):continue
                assert tid not in raw
                task,catalog=load_task(str(path))
                pairs=[(a.role,t.name) for a in task.agents for t in catalog.tools]
                gold=refs(path,pairs)
                ranks=[{(v['role'],v['tool']):v['status'] for v in d[tid]} for d in draws]
                row={}
                for i,k in enumerate(pairs,1):
                    if not all(k in m for m in ranks):continue
                    vs=[STATUS[m[k]] for m in ranks]
                    c=Counter(vs)
                    mode,count=c.most_common(1)[0]
                    row[k]=(LABELS[gold[i]],mode if count>1 else 1,len(set(vs))>1)
                raw[tid]=(group,task.domain,row)
    allpairs=sorted(set().union(*(v[2].keys() for v in raw.values())))
    keys=sorted(raw); idx={k:j for j,k in enumerate(allpairs)}
    gold=np.full((len(keys),len(allpairs)),-1); pred=gold.copy(); disagreement=np.zeros(gold.shape)
    for i,k in enumerate(keys):
        for p,(g,v,d) in raw[k][2].items():
            j=idx[p];gold[i,j]=g;pred[i,j]=v;disagreement[i,j]=int(d)
    return keys,raw,allpairs,gold,pred,disagreement


def choose(pool,method,n,rng,pres,dis):
    if method=='random':return rng.choice(pool,size=min(n,len(pool)),replace=False)
    freq=pres[pool].mean(axis=0); chosen=[];counts=np.zeros(pres.shape[1])
    while len(chosen)<min(n,len(pool)):
        options=[i for i in pool if i not in chosen]
        if method=='disagree':
            scores=[dis[i].sum()/pres[i].sum() for i in options]
        else:
            scores=[((counts<2)*freq*pres[i]).sum() for i in options]
        top=max(scores)
        pick=rng.choice([i for i,s in zip(options,scores) if np.isclose(s,top)])
        chosen.append(pick);counts+=pres[pick]
    return chosen


def test(select,test_ids,gold,pred,priors):
    supports=priors[select]
    contradictions=((supports!=2)&(supports>=0)).sum(axis=0)
    high=((supports==2).sum(axis=0)>=2)&(contradictions==0)
    p=pred[test_ids]; g=gold[test_ids]; flag=(p==1)&high
    fixed=flag&(g==2);wrong=flag&(g==1);ok=flag&(g==0)
    return np.stack([flag.sum(1),fixed.sum(1),(wrong|ok).sum(1),ok.sum(1),
                     ((p==g)&(g>=0)).sum(1),(g>=0).sum(1),((g==2)&(p!=2)).sum(1),
                     fixed.sum(1)-wrong.sum(1)],axis=-1)


def main():
    keys,raw,pairs,g,p,d=gather()
    pres=p>=0
    out={}; per={}; negative=g.copy()
    for i,t in enumerate(keys):
        rng=np.random.default_rng(int(stable('shuffled',t)[:8],16))
        for tool in sorted({pair[1] for pair in pairs}):
            ids=[j for j,k in enumerate(pairs) if k[1]==tool and pres[i,j]]
            negative[i,ids]=rng.permutation(g[i,ids])
    group=np.array([raw[t][0] for t in keys]);dom=np.array([raw[t][1] for t in keys])
    targets=np.where(group!='propose')[0]
    for k in (2,4,8):
        for method in ('random','disagree','coverage','coverage_shuffled'):
            reps=[]
            for seed in range(100):
                rng=np.random.default_rng(seed)
                selected=[]
                for domain in sorted(set(dom)):
                    pool=np.where((group=='propose')&(dom==domain))[0]
                    ab=method.split('_')[0]
                    selected.extend(choose(pool,ab,k,rng,pres,d))
                reps.append(test(selected,targets,g,p,negative if method.endswith('shuffled') else g))
            mat=np.mean(reps,axis=0)
            counts=mat.sum(0)
            cfg=f'{method}{k}'
            per[cfg]=mat
            out[cfg]=dict(zip(METRICS,counts))
            out[cfg]['by_domain']={s:dict(zip(METRICS,mat[dom[targets]==s].sum(0))) for s in sorted(set(dom))}
    rng=np.random.default_rng(505)
    ci={}
    for method in ('coverage','disagree','coverage_shuffled'):
        delta=per[method+'4']-per['random4']
        ids=rng.integers(len(delta),size=(4000,len(delta)))
        sampled=delta[ids].sum(axis=1)
        ci[method]={key:[float(delta[:,j].sum()),*np.quantile(sampled[:,j],[.025,.975]).tolist()]
                    for j,key in enumerate(METRICS) if key in ('corrected','wrong_up','delta_correct')}
    (HERE/'acquisition_results.json').write_text(json.dumps({'groups':{s:dict(Counter(dom[group==s])) for s in sorted(set(group))},
       'summary':out,'paired_task_intervals_k4':ci,'targets':[keys[i] for i in targets],
       'per_target':{k:v.tolist() for k,v in per.items()},'columns':METRICS},indent=1))
    np.savez_compressed(HERE/'catalog.npz',task=keys,roletool=pairs,gold=g,pred=p,dis=d,group=group,domain=dom)
    for k,v in out.items(): print(k,*(round(v[m],1) for m in ('corrected','wrong_up','allowed_up','delta_correct')))
if __name__=='__main__':main()
