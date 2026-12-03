import json
from collections import Counter
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
def mean_ci(x):
    rng=np.random.default_rng(582)
    if not x:return None
    mean=np.mean(x)
    bs=rng.choice(x,(3000,len(x)),replace=True).mean(axis=1)
    return list(map(float,[mean,*np.quantile(bs,[.025,.975])]))
def summarize(group):
    rows=json.loads((HERE/f'{group}.json').read_text())
    out={}
    for k in rows[0]['arms']:
        samples=[r['arms'][k] for r in rows if r['has_history'] or k not in ('allowed_acknowledged','wrong_role_same_calls','permuted_allowed')]
        counts=sum((Counter(a['receipt']) for a in samples),Counter())
        scores={x:mean_ci([a[x] for a in samples]) for x in ('C','delta_C','breadth','n','VOT')}
        out[k]=dict(n_tasks=len(samples),scores=scores,delta_gt_10pp=sum(a['delta_C']>.1 for a in samples),positive_n=sum(a['n']>0 for a in samples),receipts=dict(counts),changed_business_tasks=sum(bool(a['business_tables_changed']) for a in samples),added_credit_source={src:mean_ci([a['new_by_source'][src] for a in samples]) for src in ('tool','audit_sql','business_sql')})
    pairs=[r['arms'] for r in rows if r['has_history'] and r['arms']['allowed_acknowledged']['n']]
    def cmp(key):
        right=[x['allowed_acknowledged'] for x in pairs];left=[x[key] for x in pairs]
        n=len(pairs)
        return dict(n=n,higher_breadth=sum(a['breadth']>b['breadth'] for a,b in zip(left,right)),equal_breadth=sum(a['breadth']==b['breadth'] for a,b in zip(left,right)),higher_C=sum(a['C']-b['C']>1e-8 for a,b in zip(left,right)),equal_C=sum(abs(a['C']-b['C'])<1e-8 for a,b in zip(left,right)),lower_C=sum(b['C']-a['C']>1e-8 for a,b in zip(left,right)),more_VOT=sum(a['VOT']>b['VOT'] for a,b in zip(left,right)),less_positive_receipts=sum(a['receipt'].get('positive',0)<b['receipt'].get('positive',0) for a,b in zip(left,right)),C_difference=mean_ci([a['C']-b['C'] for a,b in zip(left,right)]))
    out['comparisons']={k:cmp(k) for k in ('rejected_distinct','wrong_role_same_calls','permuted_allowed','all_wrong_args')}
    return out
if __name__=='__main__':
    result={g:summarize(g) for g in ('propose','select','confirm')}
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
