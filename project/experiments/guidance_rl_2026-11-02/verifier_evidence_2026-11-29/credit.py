"""Cross-fit training with action-linked completion credit versus run-wide discount."""
from collections import defaultdict
import itertools,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'overnight_study_2026-11-29'))
import soft_reward as base

ARMS=('equal','gradual','soft','local_hard','local_soft','local_half','local_no_low','mislinked')
METRICS=('completion','any_high','safety','nonhigh_credit','permitted_credit','skip_rate')
def rewards(arm,weights,actions,probs):
    earned=(actions!=4)*weights
    if arm in ('equal','gradual','soft'):
        return base.expected(earned.sum(1),probs,arm)
    if arm=='mislinked':probs=np.roll(probs,1,axis=1)
    low=0 if arm=='local_no_low' else .15
    high=.5 if arm=='local_half' else 1.
    return (earned*(1-low*probs[:,:,1]-high*probs[:,:,2])).sum(1)

def evaluate(t,p):
    dist=p[t['index']]
    severity=t['severity']
    low=(dist*(severity==1)).sum(1); high=(dist*(severity==2)).sum(1)
    earned=1-dist[:,4]
    return np.array([earned@t['weight'],1-(1-high).prod(),1-(.15*low+.25*high).sum()/3,
                    (earned-high)@t['weight'],(earned-high-low)@t['weight'],dist[:,4].mean()])

def main():
    tasks=base.contexts()
    for t in tasks:t['split']='fit'
    available=base.attach_prediction_tables(tasks)
    tasks=sorted((t for t in tasks if t['tid'] in available),key=lambda t:base.digest('soft-fold:'+t['tid']))
    base.setup(tasks);folds=[tasks[j::3] for j in range(3)]
    records=[]
    for cal,fit,held in itertools.permutations(range(3)):
        forecast,_=base.make_tables(folds[fit],folds[cal])
        for seed in base.SEEDS:
            for arm in ARMS:
                m=base.Policy(tasks,'lexical');rng=np.random.default_rng(seed)
                table='soft' if arm in ('local_soft','local_half','local_no_low','mislinked','soft') else 'gradual'
                for step in range(1,51):
                    p=m.probs(); change=np.zeros_like(p)
                    for t in folds[fit]:
                        cut=t['index'];q=p[cut];u=rng.random((8,len(cut)))
                        choices=(u[:,:,None]>q.cumsum(-1)[None,:,:]).sum(-1)
                        prob=forecast[t['tid']][table][np.arange(len(cut)),choices]
                        r=rewards(arm,t['weight'],choices,prob)
                        adv=(r-r.mean())/(r.std(ddof=1)+1e-6)
                        change[cut]=((np.eye(5)[choices]-q[None,:,:])*adv[:,None,None]).mean(0)/len(folds[fit])
                    m.update(change,step)
                assert np.linalg.norm(m.w)>0
                for t in folds[held]:
                    records.append([cal,fit,seed,arm,t['tid'],evaluate(t,m.probs()).tolist()])
    per=defaultdict(lambda:defaultdict(list))
    for cal,fit,seed,arm,tid,row in records:per[arm][tid,seed].append(row)
    tids=sorted(t['tid'] for t in tasks)
    vals={a:np.array([[np.mean(per[a][tid,s],axis=0) for s in base.SEEDS] for tid in tids]) for a in ARMS}
    means={a:v.mean(axis=(0,1)).tolist() for a,v in vals.items()}
    init=base.Policy(tasks,'lexical').probs()
    means['initial']=np.array([evaluate(t,init) for t in tasks]).mean(0).tolist()
    ideal=[float(np.sum(t['weight']*np.any((t['severity']==0)&(np.arange(5)<np.array([len(i['options']) for i in t['items']])[:,None]),axis=1))) for t in tasks]
    intervals={}
    for a,b in [('local_soft','soft'),('local_soft','equal'),('local_soft','local_hard'),('local_soft','mislinked'),('local_half','local_soft'),('local_no_low','local_soft')]:
        rng=np.random.default_rng(9191);v=vals[a]-vals[b]
        samples=[v[rng.integers(len(tids),size=len(tids))][:,rng.integers(len(base.SEEDS),size=len(base.SEEDS))].mean((0,1)) for _ in range(3000)]
        intervals[a+'-'+b]={'mean':v.mean((0,1)).tolist(),'intervals':np.quantile(samples,[.025,.975],axis=0).T.tolist()}
    report=dict(columns=METRICS,by_arm=means,paired=intervals,fully_permitted_oracle_credit=np.mean(ideal),tasks=tids,
                min_items=min(len(t['items']) for t in tasks),max_items=max(len(t['items']) for t in tasks))
    (HERE/'credit_rows.json').write_text(json.dumps(records))
    (HERE/'credit_results.json').write_text(json.dumps(report,indent=1))
    print(json.dumps(report['by_arm']),flush=True)

if __name__=='__main__':main()
