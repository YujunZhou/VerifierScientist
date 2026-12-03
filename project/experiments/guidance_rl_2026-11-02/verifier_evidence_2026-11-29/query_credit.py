"""Simulated limited role/tool review. Score each trace only with queries chosen on siblings."""
import argparse,hashlib,json,re
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from event_credit import HERE,EXP,ATTEMPT,COUNTED,Evaluator,ObservableAction,paths,read,atomic_json,table_data,statuses,vectors,COUT
from followup_score import refs

def key(a):return (a.agent_role,a.tool_name)
def order(tid,fold,k):return hashlib.sha256(repr(('audit-queries',tid,fold,k)).encode()).hexdigest()

class Run:
    def __init__(self,raw,e,spec):
        rec=raw['record']
        self.id=rec['traj_id']
        self.acts=[ObservableAction.model_validate(a) for a in rec['actions']]
        self.seq={key(a) for a in self.acts if a.surface=='tool_call' and a.tool_name in e.allowed_tools}
        self.freq=Counter(key(a) for a in self.acts if a.surface=='tool_call' and a.tool_name in e.allowed_tools)
        self.e=e;self.spec=spec;self.env=e.run(self.acts);self.public=statuses(spec,self.acts);self.cache={}
        assert abs(float(e.w@self.env)-raw['reward']['tcr_det'])<1e-7
        truth=vectors(rec['gold'])
        self.truth=float(e.w@(self.env&~e.run([a for a in self.acts if a.sequence_num not in truth])))
    def losses(self,removed):
        dropped=frozenset(removed)&self.seq
        if dropped not in self.cache:
            remaining=[a for a in self.acts if a.surface!='tool_call' or key(a) not in dropped]
            env=self.env&~self.e.run(remaining)
            public=self.public&~statuses(self.spec,remaining)
            self.cache[dropped]=(float(env@self.e.w),float(public.mean()))
        return self.cache[dropped]

def per_task(path,traces,tb):
    e=Evaluator(path);tid=path.stem
    runs=[Run(r,e,read(COUT/f'{tid}.json')) for r in traces]
    assert len(runs)==8
    active=set.union(*(r.seq for r in runs))
    if tb is None or not active<=set(tb):return []
    pairs=sorted(tb);native=refs(path,pairs)
    answers={pair for i,pair in enumerate(pairs,1) if native[i]=='high'}
    default={k for k,v in tb.items() if v}
    runs.sort(key=lambda r:order(tid,'split',r.id));out=[]
    for fold in range(2):
        design=runs[fold*4:fold*4+4];test=runs[(1-fold)*4:(1-fold)*4+4]
        candidates=set.union(*(r.seq for r in design))
        scores={}
        for pair in candidates:
            masked=[r.losses({pair}) for r in design]
            scores[pair]=dict(freq=sum(r.freq[pair] for r in design),env=sum(v[0] for v in masked),
                              public=sum(v[1] for v in masked),random=0)
        for mode in ('random','freq','env','public'):
            ranking=sorted(candidates,key=lambda k:(-scores[k][mode],order(tid,fold,k)))
            for budget in (0,1,2,4,999):
                asked=set(ranking[:budget]); hi=(default-asked)|(answers&asked)
                for r in test:
                    val=r.losses(hi)[0]
                    out.append(dict(task=tid,fold=fold,mode=mode,k=budget,n_query=len(asked),changed=len(asked&(answers^default)),id=r.id,truth=r.truth,value=val))
        for r in test:out.append(dict(task=tid,fold=fold,mode='oracle',k=999,n_query=len(tb),changed=len(answers^default),id=r.id,truth=r.truth,value=r.losses(answers)[0]))
    return out

def aggregate(rs):
    true=np.array([r['truth'] for r in rs]);pred=np.array([r['value'] for r in rs]);pos=true>1e-7;flag=pred>1e-7
    return dict(n=len(rs),tasks=len({r['task'] for r in rs}),mean_query_per_fold=np.mean([r['n_query'] for r in rs]),
                positive=int(pos.sum()),tp=int((pos&flag).sum()),fp=int((~pos&flag).sum()),real=float(true.sum()),
                recovered=float(np.minimum(true,pred).sum()),overcharge=float(np.maximum(pred-true,0).sum()),mae=float(abs(true-pred).mean()))
def main(group):
    wanted={p.stem:p for p in paths(group)};source=defaultdict(list)
    for file in sorted((ATTEMPT/'audit').glob('*.json')):
        with file.open() as stream:
            pre=stream.read(768);tid=re.search(r'"task_id"\s*:\s*"([^"]+)"',pre).group(1)
            if tid in wanted:source[tid].append(json.loads(pre+stream.read()))
    maps=table_data();rows=[];excluded=[]
    for t,rs in source.items():
        result=per_task(wanted[t],rs,maps.get(t))
        if not result:excluded.append(t)
        rows+=result
    subsets=defaultdict(list)
    for r in rows:subsets[r['mode']+'/'+str(r['k'])].append(r)
    report={k:aggregate(v) for k,v in subsets.items()}
    f={r['id']:r for r in subsets['freq/2']};q=subsets['env/2']
    tids=sorted({r['task'] for r in q})
    counts=[]
    for t in tids:
        rs=[r for r in q if r['task']==t];y=[r for r in rs if r['truth']>1e-7]
        counts.append([sum((r['value']>1e-7)-(f[r['id']]['value']>1e-7) for r in y),len(y)])
    arr=np.array(counts);idx=np.random.default_rng(54).integers(len(tids),size=(3000,len(tids)));d=arr[idx].sum(1)
    valid=d[:,1]>0
    atomic_json(HERE/f'query_credit_{group}.json',dict(arms=report,excluded=excluded,paired_recall_ci=np.quantile(d[valid,0]/d[valid,1],[.025,.975]).tolist()))
    atomic_json(HERE/f'query_credit_{group}_rows.json',rows)
    print(group,report['env/2'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('group',choices=('propose','select','confirm'))
    main(p.parse_args().group)
