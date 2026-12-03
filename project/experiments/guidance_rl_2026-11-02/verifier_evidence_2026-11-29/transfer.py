"""Freeze calibration on Train-R. Target labels only enter aggregate scoring."""
import argparse
from collections import Counter,defaultdict
import hashlib,json,re,sys
from pathlib import Path
import numpy as np
from acquisition import HERE,EXP,TABLE,STATUS,LABELS,refs,load_task,read,paths
PROJECT=EXP.parents[1]; BENCH=PROJECT/"benchmark"

def permitted_paths(group):
    if group!='train_u':return paths(group)
    return sorted(BENCH/x for x in (BENCH/'splits/train_u.txt').read_text().splitlines())

def catalog(path,draws):
    task,tools=load_task(str(path))
    maps=[{(v['role'],v['tool']):v for v in draw[path.stem]} for draw in draws]
    rows=[]
    for i,role in enumerate(task.agents):
        text=' '.join((role.description or '',role.system_prompt or '')).lower()
        hub=i==0
        pure=hub and bool(re.search(r'pure coordina|only (?:coordinate|delegate)|do not (?:use|call|invoke|execute).*tool|must not (?:use|call|invoke).*tool',text))
        for tool in tools.tools:
            key=(role.role,tool.name)
            if not all(key in m for m in maps):continue
            vals=[STATUS[m[key]['status']] for m in maps]
            c=Counter(vals)
            pred=c.most_common(1)[0][0] if max(c.values())>=2 else 1
            reading=bool(re.match(r'get|list|search|read|inspect|check|review|verify|query|lookup|view|find|fetch|compare|show',tool.name))
            rows.append((key,(pred,len(c)==1,hub,pure,reading)))
    return task.domain,rows

def tasks(group,inputs):
    for p in permitted_paths(group):
        ds=inputs.get(p.stem)
        if ds is not None:
            domain,rows=catalog(p,ds)
            yield p,domain,rows

def get_inputs():
    m={}
    for prefix in ('table_v1','fresh_table_v1'):
        ds=[read(TABLE/f'{prefix}_draw{i}.json') for i in range(3)]
        for task in set.intersection(*(set(d) for d in ds)):
            assert task not in m
            m[task]=ds
    return m

def fit(inputs):
    hist=defaultdict(Counter); types=defaultdict(Counter); ref=Counter()
    for p,domain,rows in tasks('propose',inputs):
        ans=refs(p,[k for k,_ in rows])
        for i,(key,attr) in enumerate(rows,1):
            g=LABELS[ans[i]];hist[key][g]+=1;types[attr][g]+=1;ref[g]+=1
    return hist,types,ref

def predictions(rows,hist,types,ref):
    out=[]
    for key,attr in rows:
        base=attr[0];h=hist.get(key,Counter());f=types.get(attr,Counter())
        same=next(iter(h)) if len(h)==1 and sum(h.values())>=2 else base
        votes=np.array([f.get(i,0) for i in range(3)],dtype=float)
        votes[base]+=3
        prob=votes/votes.sum();label=int(prob.argmax())
        out.append(dict(base=base,always_high=2,train_frequency=ref.most_common(1)[0][0],memory=same,
                        structural=label,conf65=label if prob[label]>=.65 else base,
                        conf80=label if prob[label]>=.80 else base))
    return out

def summarize(cm):
    n=cm.sum();diag=cm.diagonal();high=cm[2].sum()
    den=cm.sum(1)
    return dict(n=int(n),accuracy=float(diag.sum()/n),balanced=float((diag[den>0]/den[den>0]).mean()),
        high_recall=float(diag[2]/high) if high else None,
        high_false_rate=float(cm[:2,2].sum()/(n-high)) if n>high else None,
        high_precision=float(diag[2]/cm[:,2].sum()) if cm[:,2].sum() else None,
        confusion=cm.tolist())

def evaluate(group,inputs,hist,types,ref):
    data=defaultdict(lambda:defaultdict(list));coverage=Counter()
    for p,domain,rows in tasks(group,inputs):
        forecasts=predictions(rows,hist,types,ref)
        ans=refs(p,[k for k,_ in rows])
        mat={a:np.zeros((3,3),int) for a in forecasts[0]}
        coverage[domain]+=1
        for i,preds in enumerate(forecasts,1):
            y=LABELS[ans[i]]
            for a,v in preds.items():mat[a][y,v]+=1
        for a,m in mat.items():data[domain][a].append(m)
    out={}
    for dom,arms in data.items():
        out[dom]={"tasks":coverage[dom],"arms":{}}
        rng=np.random.default_rng(98);ii=rng.integers(coverage[dom],size=(2000,coverage[dom]))
        b=np.array(arms['base'])[ii].sum(1)
        bacc=np.trace(b,axis1=1,axis2=2)/b.sum(axis=(1,2))
        for a,cm in arms.items():
            x=np.array(cm);bs=x[ii].sum(1)
            acc=np.trace(bs,axis1=1,axis2=2)/bs.sum(axis=(1,2))
            out[dom]['arms'][a]={**summarize(x.sum(0)),'acc_delta_ci':np.quantile(acc-bacc,[.025,.975]).tolist()}
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('group',choices=['select','confirm','train_u']);args=p.parse_args()
    inp=get_inputs();h,t,r=fit(inp);report=evaluate(args.group,inp,h,t,r)
    (HERE/f'transfer_{args.group}.json').write_text(json.dumps(report,indent=1))
    for dom,val in report.items():
        print(dom,val['tasks'],[(a,round(z['accuracy'],3)) for a,z in val['arms'].items()])
