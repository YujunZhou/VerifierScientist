"""Calculate credit interval calibration, retained weight, paired ranking, and residual mechanisms."""
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent
EPS=1e-8
ARMS=('hard','text','tier','estimated_low','all_text_low')


def w(record,mask):return sum(v for i,v in enumerate(record['weights']) if mask>>i&1)
def sign(x):return int(x>EPS)-int(x< -EPS)
def stats(row,arm):
    if arm in ('hard','text'):
        mask=row[arm];p=w(row,mask)
        return dict(lo=p,hi=p,always=mask,possible=mask,truth_attainable=mask==row['truth'],corners_accurate=True)
    return row['arms'][arm]

def summary(rows,arm):
    c=Counter();tasks=defaultdict(Counter);residual=Counter()
    for r in rows:
        z=stats(r,arm); truth=r['truth'];y=w(r,truth);a=z['always'];p=z['possible'];width=z['hi']-z['lo']
        item_error=(a&~truth)|(truth&~p)
        v=Counter(n=1,due=y>EPS,covered=z['lo']-EPS<=y<=z['hi']+EPS,
                  under=z['hi']+EPS<y,over=z['lo']>y+EPS,has_width=width>EPS,width=width,
                  point_identified=width<EPS, attainable=z['truth_attainable'],item_covered=item_error==0,
                  corner_failed=not z['corners_accurate'], same_certain=w(r,a&truth),wrong_certain=w(r,a&~truth),
                  true_weight=y, total_lower=z['lo'], true_possible=w(r,p&truth), false_possible=w(r,p&~truth),
                  lower_weighting_error_abs=abs(z['lo']-y))
        c.update(v);tasks[r['task']].update(v)
        if z['hi']+EPS<y or z['lo']>y+EPS:
            issues=r['issues']; diag=r['diagnoses']
            impacts=tuple(k for k,m in diag.items() if m==truth)
            if arm=='tier':
                low_fix=diag['tier_fix_other_low']==truth
                ok_fix=diag['tier_fix_ok']==truth
                dis='either' if low_fix and ok_fix else 'other_low' if low_fix else 'ok' if ok_fix else 'combined_or_other'
                residual[dis]+=1
            if arm=='all_text_low':
                residual['fix_ok' if diag['all_text_low_fix_ok']==truth else 'fix_false_high' if diag['all_text_low_fix_false_high']==truth else 'other']+=1
    c['width_mean']=c['width']/len(rows)
    c['cases_by_diagnostic']=dict(residual)
    return dict(c)

def ranking(rows,arm):
    gr=defaultdict(list)
    for r in rows:gr[r['window'],r['task']].append(r)
    all_counts=Counter()
    sums=defaultdict(Counter)
    for (window,tid),group in gr.items():
        assert len(group)==8
        cc=Counter()
        for a,b in combinations(group,2):
            true=sign(a['C']-w(a,a['truth'])-b['C']+w(b,b['truth']))
            if true==0:continue
            za,zb=stats(a,arm),stats(b,arm)
            la,ha=a['C']-za['hi'],a['C']-za['lo']
            lb,hb=b['C']-zb['hi'],b['C']-zb['lo']
            strict=1 if la>hb+EPS else -1 if lb>ha+EPS else 0
            lower_score=0.5+0.5*true*sign(ha-hb)
            cc.update(pairs=1,resolved=bool(strict),correct=bool(strict and strict==true),lower_score=lower_score)
            if abs(a['C']-b['C'])<EPS:
                cc.update(ties=1,tie_resolved=bool(strict),tie_correct=bool(strict and strict==true),
                          tie_lower_score=lower_score)
        all_counts.update(cc)
        sums[tid].update(cc)
    rates=[]
    for c in sums.values():
        if c['pairs']:rates.append([c['resolved']/c['pairs'],c['lower_score']/c['pairs']])
    if rates:
        vals=np.array(rates)
        ii=np.random.default_rng(94).integers(len(vals),size=(5000,len(vals)))
        all_counts['task_mean_coverage_lower_accuracy_ci']=np.vstack([vals.mean(0),np.quantile(vals[ii].mean(1),[.025,.975],axis=0)]).tolist()
    return dict(all_counts)

def main():
    states=json.loads((HERE/'states.json').read_text())
    out={};ranking_out={};cases=[]
    for subset in ['natural','control',1,2,3,4]:
        rows=[r for r in states if r['kind']==subset or r['kind']=='natural' and r['window']==subset]
        out[subset]={k:summary(rows,k) for k in ARMS}
        if subset!='control':
            ranking_out[subset]={k:ranking(rows,k) for k in ARMS}
    for r in states:
        if r['kind']=='natural':
            y=w(r,r['truth']);d={m:stats(r,m) for m in ARMS}
            if not d['tier']['lo']-EPS<=y<=d['tier']['hi']+EPS or not d['all_text_low']['lo']-EPS<=y<=d['all_text_low']['hi']+EPS:
                cases.append(dict(task=r['task'],run=r['run'],window=r['window'],truth=y,intervals={k:[v['lo'],v['hi']] for k,v in d.items()},issues=r['issues'],diagnostic_equal={k:m==r['truth'] for k,m in r['diagnoses'].items()}))
    for name,value in [('results',out),('ranking',ranking_out),('outside_cases',cases)]:
        (HERE/(name+'.json')).write_text(json.dumps(value,indent=1)+'\n')
if __name__=='__main__':main()
