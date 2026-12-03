"""Integrate role occupancy exactly and diagnose limits of observable evidence."""
from collections import Counter, defaultdict
import argparse
import numpy as np
from data import *
from assignments import ARMS,weights,credible

def summary(t,rows):
    table,base=tables(t)
    e=Evaluator(paths()[t])
    try:truth={key:severity(e,*key) for key in table}
    finally:e.base.close()
    traces={r['run']:[(a.agent_role,a.tool_name) for a in trace(r) if a.surface=='tool_call'] for r in rows}
    order=sorted(traces,key=lambda r:digest('sibling-four',t,r))
    folds={r:i//4 for i,r in enumerate(order)}
    support=[Counter(),Counter()]
    for r,items in traces.items():support[folds[r]].update(set(items))
    by_arm={}
    for arm in ARMS:
        total=Counter()
        strata=defaultdict(Counter)
        snapshot=defaultdict(Counter)
        for rid,items in traces.items():
            for (orig,tool),n in Counter(items).items():
                roles,w=weights(t,tool,orig,arm,table,base)
                for role,k in zip(roles,w):
                    if k==0:continue
                    mass=n*k/sum(w);cell=role,tool;info=table[cell]
                    predicted=info['estimated'];native=truth[cell]
                    weak=not credible(info,base[cell]);new=support[1-folds[rid]][cell]<2
                    high=native=='high';miss=high and predicted!='high'
                    total.update(call=mass,high=mass*high,tp=mass*(high and not miss),miss=mass*miss)
                    if predicted=='high':continue
                    sig=(predicted, weak,new)
                    strata[str(sig)].update(covered=mass,miss=mass*miss)
                    hist=info['calibration']
                    historic_conflict=hist.get('high',0)>0
                    snapshot[tool].update(covered=mass,miss=mass*miss)
                    for label,flag in [('prior_high',historic_conflict),('low',predicted=='low'),('both',weak and new)]:
                        c=snapshot[tool];c[label+'_flag']+=mass*flag;c[label+'_caught']+=mass*(flag and miss)
                    total['mass_'+predicted]+=mass;total['miss_'+predicted]+=mass*miss
        by_arm[arm]={'total':total,'strata':strata,'by_tool':snapshot}
    return by_arm

def report(per):
    out={}
    for arm in ARMS:
        c=Counter();bins=defaultdict(Counter);rnd=Counter()
        for t,arms in per.items():
            v=arms[arm];c.update(v['total'])
            for s,x in v['strata'].items():bins[s].update(x)
            for x in v['by_tool'].values():
                for label in ['prior_high','low','both']:
                    rnd[label+'_flag']+=x[label+'_flag'];rnd[label+'_caught']+=x[label+'_caught']
                    rnd[label+'_random']+=x[label+'_flag']*x['miss']/x['covered']
        n=sum(v['covered'] for v in bins.values())
        mixed=sum(x['covered'] for x in bins.values() if 1e-7<x['miss']<x['covered']-1e-7)
        # Optimistic post-hoc bound for this small visible feature representation only.
        budget=n*.5;caught=0.
        for s,x in sorted(bins.items(),key=lambda kv:kv[1]['miss']/kv[1]['covered'],reverse=True):
            take=min(budget,x['covered']);caught+=take*x['miss']/x['covered'];budget-=take
        out[arm]={'expected_counts':c,'call_recall':c['tp']/c['high'] if c['high'] else None,
                  'pooled_bins':bins,'mixed_signature_mass':mixed/n,'oracle_capture_at_50pct_abstain':caught/c['miss'] if c['miss'] else None,
                  'signals':{k:{'retained':(n-rnd[k+'_flag'])/n,'capture':rnd[k+'_caught']/c['miss'] if c['miss'] else None,
                                'vs_random_kept_risk':(rnd[k+'_random']-rnd[k+'_caught'])/(n-rnd[k+'_flag']) if n>rnd[k+'_flag'] else None}
                             for k in ['both','prior_high','low']}}
    return out
def main(group):
    per={t:summary(t,rs) for t,rs in groups(group).items()}
    save(f'exact_{group}.json',{'summary':report(per),'per_task':per})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('group',choices=['select','confirm']);main(p.parse_args().group)
