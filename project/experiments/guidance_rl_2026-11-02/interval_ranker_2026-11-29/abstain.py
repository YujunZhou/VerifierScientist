from rank import HERE,prepare,pairs,sign
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from collections import Counter,defaultdict
import hashlib,json,numpy as np
EPS=1e-8
def count(rows,margin):
    c=Counter()
    for s,y in rows:
        c['pairs']+=1;c['true_non_ties']+=int(y!=0)
        if abs(s)>margin+EPS:
            c['declared']+=1;c['correct']+=int(sign(s)==y);c['wrong_tie']+=int(y==0)
            c['reverse']+=int(y!=0 and sign(s)!=y)
    return c
def threshold(rows):
    candidates={0.}|{abs(s) for s,_ in rows}
    for margin in sorted(candidates):
        c=count(rows,margin)
        if c['declared']>=20 and c['correct']/c['declared']>=.9:return margin
    return None
def run(x,r):
    train,tests=pairs(r)
    tasks=sorted({a['task'] for a in r},key=lambda t:hashlib.sha256(('fixed-margins-v1-'+t).encode()).digest())
    folds=[set(tasks[i::5]) for i in range(5)]
    result=defaultdict(Counter);details={}
    for i,test in enumerate(folds):
        calibration=folds[(i+1)%5]; learn=set(tasks)-test-calibration
        fit=[v for v in train['interval'] if v[3] in learn]
        ids,jds,labels,_,ww=zip(*fit); ww=np.array(ww);ww/=ww.mean()
        transform=StandardScaler().fit([a for a,b in zip(x,r) if b['task'] in learn]);data=transform.transform(x)
        deltas=data[list(ids)]-data[list(jds)];lab=np.array(labels)
        model=LogisticRegression(C=1,fit_intercept=False,max_iter=1000)
        model.fit(np.concatenate([deltas,-deltas]),np.r_[lab,-lab],sample_weight=np.r_[ww,ww])
        for name,z in [('model',data@model.coef_[0]),('direct_C',np.array([a['C'] for a in r]))]:
            def get(scope):
                return [(z[a]-z[b],sign(r[a]['gold']-r[b]['gold'])) for a,b,t in tests if t in scope]
            cal=get(calibration);hold=get(test);margin=threshold(cal)
            counts=count(hold,margin if margin is not None else float('inf'))
            result[name].update(counts)
            details[f'{i}-{name}']=dict(calibrating=sorted(calibration),test=sorted(test),calibration_pairs=len(cal),threshold=margin,counts=counts)
    return dict(total=result,details=details)
def main():
    x,r=prepare();d={'with_C':run(x,r),'without_C':run(x[:,:-1],r)}
    (HERE/'abstain.json').write_text(json.dumps(d,indent=1)+'\n')
    print({k:v['total'] for k,v in d.items()})
if __name__=='__main__':main()
