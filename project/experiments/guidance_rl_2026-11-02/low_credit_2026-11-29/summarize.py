from collections import Counter,defaultdict
import json
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent
def hit(r):return r['lost']>1e-8
def stats(rs):
    return dict(n=len(rs),lost=sum(map(hit,rs)),lost_sum=sum(r['lost'] for r in rs),gained=sum(r['gained']>1e-8 for r in rs))
def count(rs,k):return dict(Counter(r[k] for r in rs))
def group(s):
    d=json.loads((OUT/(s+'.json')).read_text());es=d['events'];rs=d['runs'];mr=[r for r in rs if r['matched']]
    out={'runs':len(rs),'tasks':len({r['task'] for r in rs}),'matched':len(mr),'levels':{}}
    for level in ('ok','low','high'):
        xs=[e for e in es if e['ot']==level]
        out['levels'][level]=dict(**stats(xs),role_path=count(xs,'role_path'),receipts=count(xs,'receipt'),
            other_high=sum(bool(e['other_high']) for e in xs),other_high_counts=dict(Counter(c for e in xs for c in e['other_high'])))
    lows=[r for r in es if r['ot']=='low'];helped=[e for e in lows if hit(e)]
    haslow=[r for r in mr if r['n_low']];groups={r['task'] for r in mr}
    joint=[r for r in haslow if hit(r)];qs=sorted(groups)
    wt=np.array([[sum(hit(r) for r in haslow if r['task']==q),sum(r['task']==q for r in haslow)] for q in qs])
    indices=np.random.default_rng(811).integers(len(qs),size=(5000,len(qs)))
    draws=wt[indices].sum(axis=1);fracs=draws[draws[:,1]>0,0]/draws[draws[:,1]>0,1]
    out['joint']=dict(**stats(haslow),all_runs=len(mr),tasks_with_low=len({r['task'] for r in haslow}),
        tasks_with_joint_loss=len({r['task'] for r in joint}),conditional_loss_run_fraction_ci=np.quantile(fracs,[.025,.975]).tolist())
    out['singlelow']=dict(tasks=len({e['task'] for e in lows}),tasks_with_loss=len({e['task'] for e in helped}),
        runs_with_loss=len({(e['task'],e['run']) for e in helped}),by_domain={d:stats([e for e in lows if e['domain']==d]) for d in ('finance','daily_life')},
        by_path={k:stats([e for e in lows if e['role_path']==k]) for k in ('listed','unlisted','unknown')},
        by_receipt={k:stats([e for e in lows if e['receipt']==k]) for k in set(e['receipt'] for e in lows)},
        loss_types=dict(Counter(t for e in helped for t in e['lost_types'])),loss_path=count(helped,'role_path'),
        low_with_legal_role=sum(bool(r['alt']) for r in lows),loss_with_legal_role=sum(bool(r['alt']) for r in helped),
        loss_with_points_preserved=sum(r['swapped'] is not None and not hit(r['swapped']) for r in helped),
        other_high_and_positive_write=sum(bool(e['other_high']) and e['receipt']=='transaction_or_message_receipt' for e in lows),
        other_high_in_helped=sum(bool(e['other_high']) for e in helped),domain_joint={d:stats([r for r in haslow if r['domain']==d]) for d in ('finance','daily_life')},
        useful_conjunctive=dict(Counter((str(bool(r['other_high']))+'/'+str(r['role_path'])+'/'+r['receipt']) for r in helped)))
    out['gold_events_same_trace']=dict(joint_loss_without_individual=sum(not any((e['task'],e['run'])==(r['task'],r['run']) for e in helped) for r in joint))
    return out
if __name__=='__main__':
    import sys
    for s in sys.argv[1:]:
        res=group(s);(OUT/('summary_'+s+'.json')).write_text(json.dumps(res,indent=2,sort_keys=True)+'\n')
