from collections import Counter,defaultdict
import hashlib,json
from pathlib import Path
import numpy as np
from independent import ROOT,read,save,cached
from scientist_audit import metrics
from permissions import sample,paths
from acquisition import refs
from scientist_dictionary import controls


def exact():
    src=ROOT/'exact_repeat';rec=read(src/'receipts.json');summ=read(src/'summary.json')
    votes=defaultdict(list);ids=set();requests={}
    for tid,i,entry in rec:
        raw=read(src/entry['file']);req=raw['request']
        assert req['salt']=='' and req==requests.setdefault(tid,req)
        assert raw['response']['id']==entry['service_id'] and raw['response']['id'] not in ids
        ids.add(raw['response']['id'])
        assert hashlib.sha256(json.dumps(req,sort_keys=True).encode()).hexdigest()==entry['signature']
        labels=[r['label'] for r in sorted(raw['parsed']['rows'],key=lambda r:r['row'])]
        assert labels==entry['labels'] and i==len(votes[tid]);votes[tid].append(labels)
    counts=[];first=[];maj=[];both=[];incorrect=[];ns=[]
    for p in paths('confirm'):
        y=refs(p,sample(p)[0]);rows=Counter()
        for i,v in enumerate(zip(*votes[p.stem]),1):
            ref=y[i];t=Counter(v);label=t.most_common(1)[0][0] if max(t.values())>=2 else v[0]
            rows.update(n=1,first=v[0]==ref,majority=label==ref,tie=len(t)==3,unanimous=len(t)==1,
                        unanimous_wrong=len(t)==1 and ref!=v[0],persistent=ref=='high' and list(v)==['low']*3,high_low=ref=='high' and v[0]=='low')
        assert dict(rows)==summ['by_task'][p.stem]
        first.append(rows['first']);maj.append(rows['majority']);both.append(rows['persistent']);incorrect.append(rows['high_low']);ns.append(rows['n'])
    ii=np.random.default_rng(122).integers(20,size=(5000,20)); sums=lambda x:np.array(x)[ii].sum(1)
    assert np.allclose(np.quantile((sums(maj)-sums(first))/sums(ns),[.025,.975]),summ['paired_delta_ci'])
    assert np.allclose(np.quantile(sums(both)/sums(incorrect),[.025,.975]),summ['persistence_ci'])
    return {'distinct_remote_ids':len(ids),'distinct_task_requests':len(requests),'summary':summ['counts']}


def dictionary():
    root=ROOT/'scientist_dictionary';r=read(root/'report.json');base=read(ROOT/'scientist/rules_1.json')['receipt']
    old=read(Path(base['path']))['request'];signatures=defaultdict(set)
    for path in root.glob('*.json'):
        if path.name=='report.json':continue
        z,req,parsed=cached(path)
        if 'guidance' in z:
            assert req['input']==old['input'] and req['salt']==''
            prefix=path.stem.split('_')[1]
            signatures[prefix].add(req['instructions'])
        else:assert z['predictions']==[v['label'] for v in sorted(parsed['rows'],key=lambda q:q['row'])]
    ps=paths('select');answers={p.stem:list(refs(p,sample(p)[0]).values()) for p in ps}
    answers.update({tid:y for tid,_,_,y in controls()})
    for arm,rows in r['by_task'].items():
        for tid,g in answers.items():
            labels=read(root/f'{arm}_{tid}.json')['predictions']
            assert dict(metrics(labels,g))==rows[tid]
    pids=[p.stem for p in ps]
    plain=np.array([[r['by_task'][f'plain_{i}'][p]['correct'] for p in pids] for i in range(4)])
    enriched=np.array([[r['by_task'][f'dictionary_{i}'][p]['correct'] for p in pids] for i in range(4)])
    ns=np.array([len(answers[t]) for t in pids]);rng=np.random.default_rng(38);vals=[]
    for _ in range(4000):
        a=rng.integers(4,size=4);b=rng.integers(4,size=4);j=rng.integers(len(ps),size=len(ps))
        vals.append((enriched[a][:,j].mean(0)-plain[b][:,j].mean(0)).sum()/ns[j].sum())
    assert np.allclose(np.quantile(vals,[.025,.975]),r['ci'])
    return {'natural_cells':int(ns.sum()),'natural_tasks':len(ps),'controls':len(answers)-len(ps),'delta':(enriched.sum()-plain.sum())/(4*ns.sum()),'interval':r['ci']}


if __name__=='__main__':save('followup_checks.json',{'exact_repeat':exact(),'dictionary':dictionary()})
