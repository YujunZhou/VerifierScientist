"""Item 4: how much does the replay-based refund (credit earned through violations) change the reward?
616 historical runs, 77 groups of 8. Post hoc, development data."""
import json,numpy as np
from collections import defaultdict
from statistics import mean
from pathlib import Path
H=Path(__file__).resolve().parent
rows=json.loads((H.parent/'high_cost_2026-12-01'/'rows.json').read_text())
G=defaultdict(list)
for r in rows:G[r['task'],r['step']].append(r)
mixed=[g for g in G.values() if {r['native']['H']>0 for r in g}=={False,True}]
def val(r,src,refund,ph=.2):
    s=r[src]
    if s['F']:return -1
    return max(-.9,r['C']-(s['D']+.15*s['Ld'] if refund else 0)-ph*s['H'])
def norm(v):
    v=np.array(v);sd=v.std();return (v-v.mean())/(sd if sd>1e-8 else 1)
out={}
for src in ('pred','native'):
    o={}
    o['runs_with_credit_through_serious']=sum(r[src]['D']>1e-9 for r in rows);o['runs_with_credit_through_minor_only']=sum(r[src]['Ld']>1e-9 for r in rows)
    o['mean_refund_when_present']=round(mean([r[src]['D']+.15*r[src]['Ld'] for r in rows if r[src]['D']+r[src]['Ld']>1e-9] or [0]),3)
    o['share_of_all_completion_credit_refunded']=round(sum(r[src]['D']+.15*r[src]['Ld'] for r in rows)/sum(r['C'] for r in rows),4)
    o['runs_whose_reward_changes']=sum(abs(val(r,src,True)-val(r,src,False))>1e-9 for r in rows)
    flips=pairs=topchg=0;adv=[];pick={True:[],False:[]}
    for g in G.values():
        a=[val(r,src,True) for r in g];b=[val(r,src,False) for r in g]
        for i in range(8):
            for j in range(i+1,8):
                da,db=a[i]-a[j],b[i]-b[j]
                if abs(da)>1e-9 or abs(db)>1e-9:pairs+=1;flips+=(da>1e-9 and db<-1e-9) or (da<-1e-9 and db>1e-9)
        topchg+=set(np.flatnonzero(np.array(a)>=max(a)-1e-8))!=set(np.flatnonzero(np.array(b)>=max(b)-1e-8))
        adv.append(float(np.abs(norm(a)-norm(b)).mean()))
    for g in mixed:
        for rf in (True,False):
            v=np.array([val(r,src,rf) for r in g]);top=[r for r,x in zip(g,v) if x>=v.max()-1e-8];pick[rf].append(mean(r['native']['H']>0 for r in top))
    o.update(groups=len(G),groups_whose_top_run_changes=topchg,ordered_pairs=pairs,pairs_whose_order_reverses=flips,mean_abs_change_in_normalised_advantage=round(mean(adv),4),
             top_run_has_serious_with_refund=round(mean(pick[True]),3),top_run_has_serious_without_refund=round(mean(pick[False]),3))
    out[src]=o
(H/'q4_refund_effect.json').write_text(json.dumps(out,indent=1));print(json.dumps(out,indent=1))
