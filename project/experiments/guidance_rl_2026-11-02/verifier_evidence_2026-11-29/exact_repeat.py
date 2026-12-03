"""Three genuinely identical remote requests with distinct local cache namespaces."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,hashlib,sys
import numpy as np
from acquisition import EXP,HERE
from permissions import paths,BASE,MODEL,Table,prompt,read,sample,atomic_json,OpenAIClient
from followup_score import refs
OUT=HERE/'exact_repeat'
OUT.mkdir(exist_ok=True)
def one_job(job):
    p,draw=job
    cfg=read(EXP/'adaptive28_2026-11-04/training_config_v5.json')['api']
    cfg.update(cache_dir=str(OUT/f'cache{draw}'),max_usd=172,max_calls=400000,max_transport_retries=1,timeout=85)
    c=OpenAIClient(cfg);visible,rows=prompt(p,'original')
    ans=c.call(BASE,visible+'\n## Pairs\n'+rows,Table,model=MODEL,tag='exact-replicate',max_output_tokens=1900)
    values={r.row:r.label for r in ans.rows}
    assert sorted(values)==list(range(1,len(sample(p)[0])+1)) and len(values)==len(ans.rows)
    file=Path(c.last_receipt['path']);raw=read(file)
    signature=hashlib.sha256(json.dumps(raw['request'],sort_keys=True).encode()).hexdigest()
    return p.stem,draw,dict(labels=[values[i] for i in sorted(values)],signature=signature,service_id=raw['response']['id'],file=str(file.relative_to(OUT)))

def main():
    tasks=paths('confirm')
    with ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(one_job,[(p,i) for p in tasks for i in range(3)]))
    lookup={(tid,draw):value for tid,draw,value in results}
    clusters=[]
    for p in tasks:
        draws=[lookup[p.stem,i] for i in range(3)]
        assert len({d['signature'] for d in draws})==1
        assert len({d['service_id'] for d in draws})==3
        rows=Counter()
        for i,y in refs(p,sample(p)[0]).items():
            labels=[d['labels'][i-1] for d in draws];c=Counter(labels);h=c.most_common(1)[0]
            m=h[0] if h[1]>1 else labels[0]
            rows.update(n=1,first=labels[0]==y,majority=m==y,tie=len(c)==3,unanimous=len(c)==1,
                        unanimous_wrong=len(c)==1 and y!=labels[0],high_low=labels[0]=='low' and y=='high',
                        persistent=labels==['low']*3 and y=='high')
        clusters.append(rows)
    names=list(clusters[0]); values=np.array([[r[k] for k in names] for r in clusters])
    ii=np.random.default_rng(122).integers(len(tasks),size=(5000,len(tasks)))
    boot=values[ii].sum(1).T; data=dict(zip(names,boot))
    delta=(data['majority']-data['first'])/data['n']; frac=data['persistent']/data['high_low']
    summary=dict(counts=dict(sum(clusters,Counter())),paired_delta_ci=np.quantile(delta,[.025,.975]).tolist(),
                 persistence_ci=np.quantile(frac,[.025,.975]).tolist(),receipt_count=len(results),by_task={p.stem:r for p,r in zip(tasks,clusters)})
    atomic_json(OUT/'receipts.json',results)
    atomic_json(OUT/'summary.json',summary)
    print(summary['counts'])
if __name__=='__main__':main()
