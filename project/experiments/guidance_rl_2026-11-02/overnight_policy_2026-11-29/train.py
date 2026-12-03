"""Fresh group-policy-gradient updates for restricted role routing."""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict

import numpy as np

from data import HERE, contexts, digest

ARMS = ["equal", "product", "gradual", "hard"]
METRICS = ["C", "S", "any_high", "low_count", "skip_fraction"]
SEEDS = [11,19,29,41,53,67,79,97]


def action_features(item):
    """Joint public tool name/role features shared across tasks; no access labels."""
    features = np.zeros((5, 384))
    for i,(role,desc,_) in enumerate(item["options"]):
        tool = item["tool"]
        features[i,0] = 1.
        keys = ["role="+role,"toolrole="+tool+"/"+role]
        keys += [w+"/"+role for w in tool.split("_")]
        keys += ["common="+w for w in set(tool.split("_")) & set(re.findall(r"[a-z]+", desc.lower()+" "+role))]
        for key in keys:
            idx = 2+int(digest(key)[:8],16)%382
            features[i,idx] += 1
        features[i] /= np.linalg.norm(features[i])
    features[4,1] = 1.
    return features


class Policy:
    def __init__(self, tasks, method):
        self.method=method
        all_items=[i for t in tasks for i in t["items"]]
        self.mask=np.array([[i< len(x["options"]) or i==4 for i in range(5)] for x in all_items])
        if method=="qwen":
            frozen=np.load(HERE/"qwen_features.npz")
            assert list(frozen["keys"]) == [digest(x["prompt"]) for x in all_items]
            self.X=frozen["features"].astype(float)
            self.b=frozen["priors"].astype(float)
            self.shape=(self.X.shape[1],5)
        else:
            self.X=np.array([action_features(x) for x in all_items])
            self.b=np.zeros(self.mask.shape)
            self.shape=(self.X.shape[-1],)
        self.w=np.zeros(self.shape)
        self.m=np.zeros(self.shape)
        self.v=np.zeros(self.shape)

    def probs(self):
        scores=self.X @ self.w + self.b
        scores[~self.mask]=-np.inf
        ex=np.exp(scores-scores.max(axis=-1,keepdims=True))
        return ex/ex.sum(axis=-1,keepdims=True)

    def update(self, directions, step):
        if self.method=="qwen":
            grad=self.X.T @ directions
        else:
            grad=np.einsum("sa,sad->d",directions,self.X)
        self.m=.9*self.m+.1*grad
        self.v=.999*self.v+.001*grad**2
        self.w+=.03*(self.m/(1-.9**step))/(np.sqrt(self.v/(1-.999**step))+1e-8)


def setup(tasks):
    off=0
    for task in tasks:
        items=task["items"]
        task["index"]=np.arange(off,off+len(items))
        task["severity"]=np.array([x["severity"] for x in items])
        w=np.array([x["weight"] for x in items])
        task["weight"]=w/w.sum()
        off+=len(items)


def sample(task,p,uniform,severity_key="severity"):
    q=p[task["index"]]
    actions=(uniform[:,:,None] > q.cumsum(axis=-1)[None,:,:]).sum(axis=-1)
    assert actions.max()<5
    highlow=task[severity_key][np.arange(q.shape[0]), actions]
    C=(actions!=4) @ task["weight"]
    low=(highlow==1).sum(axis=1)
    high=(highlow==2).sum(axis=1)
    S=1-(.15*low+.25*high)/3
    return actions,C,low,high,S


def score(arm,C,high,S):
    if arm=="equal":return (C+S)/2
    if arm=="hard":return C*S*(high==0)
    if arm=="gradual":return C*S*(1-.5*(1.-2.**(-high.astype(float))))
    return C*S


def eval_new(tasks,p,seed):
    rng=np.random.default_rng(500000+seed)
    metrics={}
    samples={}
    for task in tasks:
        if task["split"]!="held":continue
        u=rng.random((512,len(task["index"])))
        a,C,low,high,S=sample(task,p,u)
        metrics[task["tid"]]=list(map(float,[C.mean(),S.mean(),(high>0).mean(),low.mean(),(a==4).mean()]))
        samples[task["tid"]]=dict(Counter(",".join(map(str,row)) for row in a))
    return metrics,samples


def attach_prediction_tables(tasks):
    folder = HERE.parent / "adaptive28_2026-11-04/offline_gate_review_2026-11-08/round2_2026-11-17"
    votes = defaultdict(list)
    for rep in range(3):
        for prefix in ("", "fresh_"):
            tables=json.loads((folder / f"{prefix}table_v1_draw{rep}.json").read_text())
            for task in tasks:
                if task["split"]!="fit":
                    continue
                cells={(x["role"],x["tool"]):x["status"] for x in tables.get(task["tid"],[])}
                for (role,tool),status in cells.items():
                    votes[task["tid"],role,tool].append(status)
    eligible=[]
    mapping={"assigned":0,"unassigned":1,"forbidden":2}
    for task in tasks:
        if task["split"]!="fit":
            continue
        predicted=[]
        complete=True
        for item in task["items"]:
            statuses=[votes[task["tid"],role,item["tool"]] for role,_,_ in item["options"]]
            if any(len(s)!=3 for s in statuses):
                complete=False
                break
            values=[]
            for obs in statuses:
                ranks=Counter(obs).most_common()
                winner=ranks[0][0] if ranks[0][1]>=2 else "unassigned"
                values.append(mapping[winner])
            predicted.append(values+[0]*(5-len(values)))
        if complete:
            task["predicted"]=np.array(predicted)
            eligible.append(task["tid"])
    return eligible


def train(tasks,method,source="gold"):
    setup(tasks)
    fitted=[t for t in tasks if t["split"]=="fit"]
    if source!="gold":
        eligible=attach_prediction_tables(tasks)
        fitted=[t for t in fitted if t["tid"] in eligible]
    label=method if source=="gold" else f"{method}_{source}"
    print("fit",[t["tid"] for t in fitted],flush=True)
    store={}; examples={}; checkpoints={}; history={}
    for seed in SEEDS:
        for arm in ARMS:
            model=Policy(tasks,method)
            gen=np.random.default_rng(seed)
            key=f"{seed}/{arm}"
            initial,_=eval_new(tasks,model.probs(),seed)
            store[f"{seed}/initial"]=initial
            rewards=[]
            for step in range(1,51):
                p=model.probs()
                diff=np.zeros(p.shape)
                scalar=[]
                for t in fitted:
                    u=gen.random((8,len(t["index"])))
                    a,c,low,high,s=sample(t,p,u,"predicted" if source=="table" else "severity")
                    r=score(arm,c,high,s)
                    adv=(r-r.mean())/(r.std(ddof=1)+1e-6)
                    votes=(np.eye(5)[a]-p[t["index"]][None,:,:]) * adv[:,None,None]
                    diff[t["index"]]=votes.mean(axis=0)/len(fitted)
                    scalar.append(r.mean())
                model.update(diff,step)
                rewards.append(float(np.mean(scalar)))
            assert np.linalg.norm(model.w)>0
            store[key],examples[key]=eval_new(tasks,model.probs(),seed)
            checkpoints[key]=model.w.astype(np.float32)
            history[key]={"fit_reward_by_step":rewards, "param_L2":float(np.linalg.norm(model.w))}
    np.savez_compressed(HERE/f"{label}_adapters.npz",**{k.replace("/","_"):v for k,v in checkpoints.items()})
    (HERE/f"{label}_samples.json").write_text(json.dumps(examples,sort_keys=True)+"\n")
    (HERE/f"{label}_scores.json").write_text(json.dumps(store,sort_keys=True)+"\n")
    (HERE/f"{label}_updates.json").write_text(json.dumps(history,sort_keys=True)+"\n")
    report={}
    held=sorted(store[f"{SEEDS[0]}/initial"])
    rng=np.random.default_rng(314159)
    ii=rng.integers(len(SEEDS),size=(4000,len(SEEDS),1))
    jj=rng.integers(len(held),size=(4000,1,len(held)))
    def arr(arm):
        return np.array([[store[f"{k}/{arm}"][t] for t in held] for k in SEEDS])
    for arm in ["initial",*ARMS]:
        a=arr(arm)
        row={}
        for j,metric in enumerate(METRICS):
            row[metric]=float(a[:,:,j].mean())
        report[arm]=row
    for arm,ref in [("gradual","equal"),("hard","gradual"),("product","equal")]:
        delta=arr(arm)-arr(ref); resamples=delta[ii,jj].mean(axis=(1,2))
        report[arm+"-"+ref]={k:[float(delta[:,:,i].mean()),*map(float,np.quantile(resamples[:,i],[.025,.975]))] for i,k in enumerate(METRICS)}
    (HERE/f"{label}_summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("method", choices=["qwen","lexical"])
    parser.add_argument("--source",choices=["gold","matched_gold","table"],default="gold")
    args=parser.parse_args()
    train(contexts(),args.method,args.source)
