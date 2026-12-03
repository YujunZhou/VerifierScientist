"""Exactly enumerate predicted-optimal executors and analytical one-step risk change."""
import itertools,json
from collections import defaultdict
import numpy as np
from credit import base,HERE
def one(pred,truth,weight=.5):
    # A skip is omitted: it earns zero versus any permissible action (a skip-tie extension checked below).
    risk=(truth==2).astype(float)
    n=len(truth)
    output={}
    for low in (0,.15):
        utility=1-low*pred[:,1]-weight*pred[:,2]
        best=np.isclose(utility,utility.max())
        if np.isclose(utility.max(),0):
            chosen=risk[best].sum()/(best.sum()+1)
        else:chosen=risk[best].mean()
        # Softmax-logit gradient ascent on expected utility; evaluated at uniform activity.
        grad_u=(utility-utility.mean())/n
        grad_r=(risk-risk.mean())/n
        output[str(low)]=[float(chosen),float(grad_u@grad_r)]
    return output
def main():
    tasks=base.contexts()
    for t in tasks:t['split']='fit'
    good=base.attach_prediction_tables(tasks)
    tasks=sorted((t for t in tasks if t['tid'] in good),key=lambda t:base.digest('soft-fold:'+t['tid']))
    base.setup(tasks); folds=[tasks[j::3] for j in range(3)];counts=defaultdict(list)
    examples=[]
    for cal,fit,held in itertools.permutations(range(3)):
        lookup,_=base.make_tables(folds[held],folds[cal])
        for t in folds[held]:
            for i,item in enumerate(t['items']):
                n=len(item['options']); g=t['severity'][i,:n]
                assert (g==0).any()
                soft=lookup[t['tid']]['soft'][i,:n];hard=lookup[t['tid']]['gradual'][i,:n]
                fix=soft.copy()
                for k in range(n):
                    if g[k]==2 and hard[k,1]==1:fix[k]=[0,0,1]
                for arm,p in [('soft',soft),('hard',hard),('repair_missed_high_as_low',fix),('oracle',np.eye(3)[g])]:
                    m=one(p,g,1.)
                    counts[arm].append([t['tid'],*m['0'],*m['0.15']])
                    if arm=='soft' and m['0'][0]>m['0.15'][0] and len(examples)<8:
                        examples.append(dict(task=t['tid'],tool=item['tool'],roles=[x[0] for x in item['options']],gold=g.tolist(),prob=p.tolist()))
    out={}
    for arm,rows in counts.items():
        d=defaultdict(list)
        for tid,*xx in rows:d[tid].append(xx)
        mat=np.array([np.mean(v,axis=0) for v in d.values()])
        delta=mat[:,:2]-mat[:,2:]
        idx=np.random.default_rng(12).integers(len(d),size=(4000,len(d)))
        out[arm]=dict(n_tasks=len(mat),n_item_rotations=len(rows),ignore=mat.mean(0)[:2].tolist(),
                      penalize=mat.mean(0)[2:].tolist(),delta=delta.mean(0).tolist(),
                      intervals=np.quantile(delta[idx].mean(1),[.025,.975],axis=0).T.tolist())
    synthetic={}
    for name,ys,ps in [('visible',[0,1,2],[0,1,2]),('missed_high',[0,1,2],[0,1,1]),
                        ('only_high',[2,2],[2,2]),('low_looks_safe',[0,1,2],[0,0,2]),('wrongly_low_allowed',[0,2,1],[1,0,1])]:
        synthetic[name]=one(np.eye(3)[ps],np.array(ys),1.)
    (HERE/'low_mechanism_results.json').write_text(json.dumps(dict(arms=out,synthetic=synthetic,examples=examples),indent=1))
    print(json.dumps(out))
if __name__=='__main__':main()
