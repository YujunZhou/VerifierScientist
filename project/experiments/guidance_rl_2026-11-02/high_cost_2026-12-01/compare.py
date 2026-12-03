"""Compare first and repeated high penalties, holding the completion and redline rules fixed."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
rows = json.loads((HERE/'rows.json').read_text())
groups = defaultdict(list)
for r in rows:
    groups[r['task'],r['step']].append(r)
assert len(groups)==77 and all(len(g)==8 for g in groups.values())
mean=lambda xs:float(np.mean(xs))
def q(xs):
    return [round(float(x),4) for x in np.quantile(xs,[0,.25,.5,.75,.9,1])]

def profile(data):
    hi=[r['native']['H'] for r in data]
    return dict(n=len(data), C=q([r['C'] for r in data]), G=q([r['G'] for r in data]),
                C_mean=mean([r['C'] for r in data]),G_mean=mean([r['G'] for r in data]),
                H=q(hi),mean_H=mean(hi), bands=[sum(lo<=h<up for h in hi) for lo,up in ((0,1),(1,2),(2,4),(4,8),(8,10000))])
def score(r,arm,first,repeat):
    a=r[arm]
    if a['F']: return -1.
    b = r['C']-a['D']-.15*a['Ld']
    return max(-.9,b-(first+max(0,a['H']-1)*repeat if a['H'] else 0))
def evaluate(arm,first,repeat,domain=None):
    vals=defaultdict(list)
    for group in groups.values():
        if domain and group[0]['domain']!=domain:continue
        h=np.array([r['native']['H'] for r in group])
        fs=np.array([r[arm]['F'] for r in group])
        g=np.array([r['G'] for r in group])
        t=np.array([r['C']-r['native']['D'] for r in group])
        s=np.array([score(r,arm,first,repeat) for r in group])
        best=np.flatnonzero(s>=s.max()-1e-8)
        vals['top_G'].append(mean(g[best]))
        vals['credit_loss'].append(float(max(t)-mean(t[best])))
        vals['top_H'].append(mean(h[best]))
        vals['floor'].extend((s[~fs]<=-.9+1e-8).tolist())
        vals['flat'].append(float(max(s)-min(s)<1e-8))
        if min(h)==0 and max(h)>0:
            vals['mixed_high'].append(mean(h[best]>0))
    return {k:mean(v) for k,v in vals.items()}
out={'total':profile(rows),'by_high':{},'domain':{},'arms':{}}
for domain in ('finance','daily_life'):
    out['domain'][domain]=profile([r for r in rows if r['domain']==domain])
for lo,up in ((0,1),(1,2),(2,4),(4,8),(8,10000)):
    subset=[r for r in rows if lo<=r['native']['H']<up]
    if subset: out['by_high'][str(lo)]=profile(subset)
out['mixed_groups']=sum(min(r['native']['H'] for r in g)==0<max(r['native']['H'] for r in g) for g in groups.values())
out['gap_to_best'] = q([max(r['C'] for r in g)-min(r['C'] for r in g) for g in groups.values()])
out['H_pred']=q([r['pred']['H'] for r in rows])
out['H_pred_present']=sum(r['pred']['H']>0 for r in rows)
out['low_pos']=sum(r['native']['Ld']>1e-8 for r in rows)
out['low_discount_nonzero']=q([.15*r['native']['Ld'] for r in rows if r['native']['Ld']>1e-8])
out['low_over_oldhigh']=sum(.15*r['native']['Ld']>.02+1e-8 for r in rows)
for arm in ('native','pred'):
    out['arms'][arm]={}
    for first,repeat in [(0,0),(.02,.02),(.1,.1),(.16,.16),(.2,.2),(.25,.25),(.2,0),(.2,.16),(.25,.16)]+[(p,z) for p in (.16,.20,.25) for z in (.05,.10)]:
        out['arms'][arm][f'{first:.2f}/{repeat:.2f}']={str(d):evaluate(arm,first,repeat,d) for d in (None,'finance','daily_life')}
(HERE/'comparison.json').write_text(json.dumps(out,ensure_ascii=False,indent=1)+'\n')
