"""Learn completion score scale from development-only examples, retaining rank controls."""
import itertools,json
from pathlib import Path
import numpy as np
from completion import OUT,paths,load_task,atomic_json

def fit(rows,features):
    X=np.array([[r.get(k,1.) for k in features] for r in rows]);y=np.array([r['gold'] for r in rows])
    # Enumerate active sets for at most two slope constraints. Always fit a free intercept.
    best=None
    for n in range(len(features)):
        for picked in itertools.combinations(range(1,len(features)),n):
            idx=[0,*picked]
            vals=np.linalg.lstsq(X[:,idx],y,rcond=None)[0]
            if any(vals[1:]<0):continue
            w=np.zeros(len(features));w[idx]=vals
            mse=np.square(y-X@w).mean()
            if best is None or mse<best[0]:best=mse,w
    return dict(zip(features,best[1].tolist()))

def predict(r,param):return float(np.clip(sum(v*r.get(k,1.) for k,v in param.items()),0,1))
def metric(rs,param):
    y=np.array([r['gold'] for r in rs]);x=np.array([predict(r,param) for r in rs]);order=[]
    for i,j in itertools.combinations(range(len(y)),2):
        if abs(y[i]-y[j])<1e-8:continue
        direction=0 if abs(x[i]-x[j])<1e-8 else np.sign(x[i]-x[j])
        order.append(.5+.5*direction*np.sign(y[i]-y[j]))
    return dict(mae=float(abs(x-y).mean()),order=float(np.mean(order)) if order else None)

def learn(rows,tasks,dms):
    setups={'mean':['one'],'fitted_breadth':['one','breadth'],'fitted_mid':['one','mid'],'joint':['one','breadth','mid']}
    params={g:{arm:fit([r for t in tasks if g=='all' or dms[t]==g for r in rows[t]],f) for arm,f in setups.items()}
         for g in ('all',*sorted(set(dms[t] for t in tasks)))}
    for v in params.values():v.update(breadth={'breadth':1.},mid={'mid':1.},average={'mid':.5,'breadth':.5})
    return params
def main():
    allrows=json.loads((OUT/'per_run.json').read_text())
    splits={};dms={}
    for s in ('propose','select','confirm'):
        for p in paths(s):
            if p.stem in allrows:
                splits[p.stem]=s;dms[p.stem]=load_task(str(p))[0].domain
    param=learn(allrows,[t for t,v in splits.items() if v=='propose'],dms)
    atomic_json(OUT/'cheap_coefficients.json',param)
    reports={}
    for s in ('propose','select','confirm'):
        tids=[t for t,v in splits.items() if v==s]
        for mode in ('all','within','cross'):
            per={}
            for t in tids:
                group='all' if mode=='all' else dms[t] if mode=='within' else next(d for d in set(dms.values()) if d!=dms[t])
                per[t]={k:metric(allrows[t],pars) for k,pars in param[group].items()}
            out={}
            for m in ('mae','order'):
                tt=[t for t in tids if per[t]['joint'][m] is not None]
                data={k:np.array([per[t][k][m] for t in tt]) for k in param['all']}
                diff=data['joint']-data['breadth'];idx=np.random.default_rng(514).integers(len(tt),size=(3000,len(tt)))
                out[m]={**{k:v.mean() for k,v in data.items()},'n':len(tt),'joint_minus_breadth_ci':np.quantile(diff[idx].mean(1),[.025,.975]).tolist()}
            reports[s+'/'+mode]=out
    atomic_json(OUT/'cheap_results.json',reports)
    print(json.dumps(reports['confirm/all']))
if __name__=='__main__':main()
