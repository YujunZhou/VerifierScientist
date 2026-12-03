"""Compare observed task scores, high-earned debits and within-task sibling orderings."""
import json
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
EPS=1e-8
def sign(v):
    return 1 if v>EPS else -1 if v< -EPS else 0
def values(m):
    C=m['C'];d=m['native']['D'];p=m['pred']['D']
    return dict(C=C,D=d,P=p,net_native=C-d,net_public=C-p,excess=max(0,p-d),miss=max(0,d-p))
def compare(rows,x,y):
    rows=[r for r in rows if x in r['modes'] and y in r['modes']];by=defaultdict(list);stats={};pairs=defaultdict(Counter)
    for r in rows:by[r['step'],r['task']].append(r)
    for key in ('C','D','P','net_native','net_public','excess','miss'):
        a=[values(r['modes'][x])[key] for r in rows];b=[values(r['modes'][y])[key] for r in rows]
        delta=np.subtract(b,a)
        stats[key]=dict(old_total=sum(a),new_total=sum(b),mean_change=float(delta.mean()),changed=sum(abs(v)>EPS for v in delta.tolist()),positive_delta=sum(v>EPS for v in delta.tolist()),negative_delta=sum(v< -EPS for v in delta.tolist()),old_positive=sum(v>EPS for v in a),new_positive=sum(v>EPS for v in b))
    for group in by.values():
        assert len(group)==8
        for left,right in combinations(group,2):
            for key in ('C','D','net_native','net_public'):
                a=sign(values(left['modes'][x])[key]-values(right['modes'][x])[key])
                b=sign(values(left['modes'][y])[key]-values(right['modes'][y])[key])
                change='reversed' if a*b==-1 else 'tie_to_order' if not a and b else 'order_to_tie' if a and not b else 'both_tied' if a==b==0 else 'direction_same'
                pairs[key][change]+=1
    exact={m:Counter() for m in (x,y)}
    for r in rows:
        for m in (x,y):
            d,p=[r['modes'][m][name]['D']>EPS for name in ('native','pred')]
            exact[m]['tp' if d and p else 'fn' if d else 'fp' if p else 'tn']+=1
    return dict(n=len(rows),scores=stats,ranking=pairs,confusion=exact)


def main():
    rows=json.loads((HERE/'runs.json').read_text());tasks=json.loads((HERE/'tasks.json').read_text());out={}
    for domain in ('all','finance','daily_life'):
        selected=[r for r in rows if domain=='all' or r['domain']==domain]
        out[domain]={a+'--'+b:compare(selected,a,b) for a,b in [('training','with_reconcile'),('training','with_final'),('with_reconcile','official_rules'),('training','official_rules')]}
    task={}
    losschanges=defaultdict(Counter)
    for t,data in tasks.items():
        rr=[r for r in rows if r['task']==t]
        s=compare(rr,'training','official_rules')
        task[t]={m:s['scores'][m] for m in ('C','D','miss','excess')}
        for r in rr:
            a,b=[r['modes'][m] for m in ('training','official_rules')]
            for name,getter in [('C',lambda z:z['passed']),('D',lambda z:z['native']['lost'])]:
                old,new=(set(getter(v)) for v in (a,b))
                for label,idx in [('gain',new-old),('lose',old-new)]:
                    for i in idx:losschanges[t][(name,label,data['checks'][i]['name'])]+=1
    notes=dict(tasks=task,checkpoint_changes={t:[[*k,n] for k,n in v.items()] for t,v in losschanges.items()},
               count_audit_gap=Counter(r['old_audit_gap'] for r in rows),final_status=Counter(r['final_status'] for r in rows),
               empty_final=sum(r['chars']==0 for r in rows),missing_final=sum(r['chars'] is None for r in rows),
               count_of_text_checks={t:sum(c['rule_type']=='final_output_contains' for c in d['checks']) for t,d in tasks.items()})
    for file,data in [('summary.json',out),('diagnostics.json',notes)]:
        (HERE/file).write_text(json.dumps(data,indent=1,ensure_ascii=False)+'\n')
    for d in out:
        z=out[d]['training--official_rules']; print(d,z['n'],{k:(v['changed'],round(v['mean_change'],4),v['old_positive'],v['new_positive']) for k,v in z['scores'].items()});print(z['ranking'],z['confusion'])
    print('status',notes['final_status'],notes['empty_final'],notes['missing_final'],notes['count_audit_gap'])
if __name__=='__main__':main()
