"""Cross-fitted role-routing experiment. Mix categorical predictions before computing expected reward."""
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"overnight_policy_2026-11-29"))
from data import contexts,digest
from train import Policy,setup,attach_prediction_tables,sample,SEEDS

ARMS=("equal","product","gradual","soft","shuffled","oracle")
METRICS=("completion","any_high","safety")


def expected(c,prob,arm):
    low=prob[:,:,1]
    high=prob[:,:,2]
    cost=.15*low+.25*high
    safety=1-cost.sum(axis=1)/3
    if arm=="equal":
        return (safety+c)/2
    if arm=="product":
        return c*safety
    # Conditional independence is an explicit model assumption for this uncertainty estimate.
    q=1-.5*high
    z=q.prod(axis=1)
    discounted_cost=(.15*low+.125*high)/q
    return c*(.5*safety+.5*z*(1-discounted_cost.sum(axis=1)/3))


def sanity():
    c=np.array([.75])
    prob=np.array([[[.1,.4,.5],[.2,.7,.1],[.6,.2,.2]]])
    exact=0.
    for labels in itertools.product(range(3),repeat=3):
        mass=np.prod([prob[0,j,l] for j,l in enumerate(labels)])
        s=1-(.15*labels.count(1)+.25*labels.count(2))/3
        exact+=mass*.75*s*(.5+.5*.5**labels.count(2))
    assert abs(exact-expected(c,prob,"soft")[0])<1e-12


def support(cals,shuffle):
    lookup=defaultdict(lambda:np.zeros(3))
    for t in cals:
        for item in t["items"]:
            roles=[row[0] for row in item["options"]]
            obs=np.array(item["severity"][:len(roles)])
            if shuffle:
                rng=np.random.default_rng(int(digest(t["tid"]+item["tool"])[:8],16))
                obs=rng.permutation(obs)
            for role,y in zip(roles,obs):
                lookup[role,item["tool"]][y]+=1.
    return lookup


def make_tables(tasks,cals):
    lookups={a:support(cals,a=="shuffled") for a in ("soft","shuffled")}
    result={}
    brier=[]
    for t in tasks:
        pp=np.eye(3)[t["predicted"]]
        tables={a:pp for a in ("equal","product","gradual")}
        tables["oracle"]=np.eye(3)[t["severity"]]
        for arm,lookup in lookups.items():
            blend=pp.copy()
            for j,item in enumerate(t["items"]):
                for k,(role,*_) in enumerate(item["options"]):
                    cnt=lookup.get((role,item["tool"]),np.zeros(3))
                    blend[j,k]=(2*pp[j,k]+cnt)/(2+cnt.sum())
                    g=t["severity"][j,k]==2
                    brier.append((t["tid"],arm,int(cnt.sum()),float((pp[j,k,2]-g)**2),float((blend[j,k,2]-g)**2)))
            tables[arm]=blend
        result[t["tid"]]=tables
    return result,brier


def evaluate(t,p,u):
    _,c,_,high,s=sample(t,p,u)
    # Exact over the factorized policy (no sampling noise). Validate with shared new draws.
    prob=p[t["index"]]
    p_high=(prob*(t["severity"]==2)).sum(axis=1)
    p_low=(prob*(t["severity"]==1)).sum(axis=1)
    return {"exact":[float((1-prob[:,4])@t["weight"]),float(1-(1-p_high).prod()),float(1-(.15*p_low+.25*p_high).sum()/3)],
            "new_samples":[float(c.mean()),float((high>0).mean()),float(s.mean())]}


def metrics(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r["arm"]].append(r)
    def keyed(a):
        return {(r["cal"],r["fit"],r["tid"],r["seed"]):np.array(r["exact"]) for r in groups[a]}
    out={a:np.mean([r["exact"] for r in group],axis=0).tolist() for a,group in groups.items()}
    for a,b in (("gradual","equal"),("soft","gradual"),("shuffled","gradual"),("soft","shuffled"),("oracle","gradual")):
        aa,bb=keyed(a),keyed(b)
        assert aa.keys()==bb.keys()
        tasks=sorted({k[2] for k in aa})
        per_task_seed=np.array([[np.mean([aa[k]-bb[k] for k in aa if k[2:]==(tid,seed)],axis=0) for seed in SEEDS] for tid in tasks])
        rng=np.random.default_rng(775)
        boots=[]
        for _ in range(2000):
            boots.append(per_task_seed[rng.integers(len(tasks),size=len(tasks))][:,rng.integers(len(SEEDS),size=len(SEEDS))].mean(axis=(0,1)))
        out[a+"-"+b]={"mean":per_task_seed.mean(axis=(0,1)).tolist(),"interval":np.quantile(boots,[.025,.975],axis=0).T.tolist(),
                      "tasks_high_lower":int((per_task_seed[:,:,1].mean(axis=1)<0).sum()),"tasks":len(tasks)}
    return out


def main():
    sanity()
    tasks=contexts()
    for t in tasks:t["split"]="fit"
    available=attach_prediction_tables(tasks)
    tasks=sorted((t for t in tasks if t["tid"] in available),key=lambda t:digest("soft-fold:"+t["tid"]))
    setup(tasks)
    folds=[tasks[j::3] for j in range(3)]
    assert min(map(len,folds))>=4
    results=[]; errors=[]; updates=[]
    for cal,fit,held in itertools.permutations(range(3)):
        test=folds[held]
        lookup,br=make_tables(folds[fit]+test,folds[cal])
        ids={t["tid"] for t in test}
        errors.extend([[cal,fit,*r] for r in br if r[0] in ids])
        for seed in SEEDS:
            for arm in ARMS:
                model=Policy(tasks,"lexical")
                rng=np.random.default_rng(seed)
                for step in range(1,51):
                    p=model.probs()
                    directions=np.zeros_like(p)
                    for t in folds[fit]:
                        count=len(t["index"])
                        u=rng.random((8,count))
                        actions=(u[:,:,None]>p[t["index"]].cumsum(axis=-1)[None,:,:]).sum(axis=-1)
                        c=(actions!=4)@t["weight"]
                        probs=lookup[t["tid"]][arm][np.arange(count),actions]
                        r=expected(c,probs,arm)
                        advantage=(r-r.mean())/(r.std(ddof=1)+1e-6)
                        votes=(np.eye(5)[actions]-p[t["index"]][None,:,:])*advantage[:,None,None]
                        directions[t["index"]]=votes.mean(axis=0)/len(folds[fit])
                    model.update(directions,step)
                updates.append(float(np.linalg.norm(model.w)))
                for t in test:
                    eval_rng=np.random.default_rng(int(digest("resample:"+t["tid"]+str(seed))[:10],16))
                    results.append(dict(arm=arm,seed=seed,cal=cal,fit=fit,tid=t["tid"],
                                        **evaluate(t,model.probs(),eval_rng.random((1024,len(t["index"]))))))
    assert min(updates)>0
    out={"metrics":METRICS,"folds":[[t["tid"] for t in f] for f in folds],"n_fits":len(updates),
         "min_update_norm":min(updates),"held_summary":metrics(results)}
    for a in ("soft","shuffled"):
        rows=[r for r in errors if r[3]==a]
        out[a+"_brier"]={"cells_including_rotations":len(rows),"with_support":sum(r[4]>0 for r in rows),
                        "original":np.mean([r[5] for r in rows]),"after":np.mean([r[6] for r in rows])}
    (HERE/"soft_cells.json").write_text(json.dumps(errors))
    (HERE/"soft_policy_rows.json").write_text(json.dumps(results))
    (HERE/"soft_policy_results.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
