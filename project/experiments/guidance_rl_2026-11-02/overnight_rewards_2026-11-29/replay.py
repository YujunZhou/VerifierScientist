import argparse
from collections import defaultdict
import hashlib
import json
from itertools import combinations
import numpy as np
from inputs import HERE, collect, split_ids
from reward import progressive

GRID=(.25,.5,.75)
ARMS=['mean','product','all_high','receipt','receipt_strict'] + [
    f'{kind}{int(a*100)}' for kind in ('fixed','progressive','low_only') for a in GRID]
METRICS=('informative','high_positive','mixed_high_positive','clean_negative','same_g_rank_c',
         'same_c_rank_g','conflict_safe','receipt_positive','zero','mean_abs_error','false_zero',
         'miss_zero','sign_numerical_gap','all_high_positive','receipt_hit','receipt_false','receipt_miss',
         'receipt_precision','receipt_recall','signed_mean_high','same_direction')
SOURCES=('oracle','judge')
OBJECTIVES={'informative':1,'mixed_high_positive':-1,'same_g_rank_c':1,'same_c_rank_g':1}
EPS=1e-9


def scores(c, signal):
    s,d=signal.safety,signal.d
    product=c*s
    out=[(c+s)/2,product,0. if d else product,0. if signal.filled else product,
         0. if signal.strict else product]
    out.extend(product*(1-a*(d>0)) for a in GRID)
    out.extend(progressive(c,s,d,a) for a in GRID)
    out.extend(progressive(c,signal.low,d,a) for a in GRID)
    return out


def track(rows):
    c=np.array([r.c for r in rows])
    g=np.array([r.oracle.safety for r in rows])
    high=np.array([r.oracle.d>0 for r in rows])
    clear=(~high) & (c>EPS)
    receipt=np.array([r.oracle.filled for r in rows])
    vals=np.array([[scores(r.c,getattr(r,src)) for r in rows] for src in SOURCES])
    out=np.zeros((2,len(ARMS),len(METRICS),2))
    pairs=np.array(list(combinations(range(8),2)))
    left,right=pairs[:,0],pairs[:,1]
    def sign(x):return np.where(abs(x)<EPS,0,np.sign(x))
    dc,dg=sign(c[left]-c[right]),sign(g[left]-g[right])
    for src in range(2):
        for j,arm in enumerate(ARMS):
            v=vals[src,:,j]
            adv=v-v.mean()
            plus=adv>EPS
            sd=v.std(ddof=1)
            normalized=adv/(sd+1e-6)
            directions=sign(v[left]-v[right])
            false=(v<=EPS)&(vals[0,:,j]>EPS)
            missed=(v>EPS)&(vals[0,:,j]<=EPS)
            trig=np.array([getattr(r,SOURCES[src]).strict if arm=='receipt_strict' else getattr(r,SOURCES[src]).filled for r in rows])
            def rate(name,n,d):out[src,j,METRICS.index(name)]=[n,d]
            def binary(name,values,sel):rate(name,values[sel].sum(),sel.sum())
            rate('informative',int(v.max()-v.min()>EPS),1)
            rate('zero',sum(v<=EPS),8)
            binary('high_positive',plus,high)
            binary('mixed_high_positive',plus,high & clear.any())
            binary('all_high_positive',plus,high & high.all())
            binary('clean_negative',adv < -EPS,clear)
            binary('receipt_positive',plus,receipt)
            rate('mean_abs_error',abs(v-vals[0,:,j]).sum(),8)
            binary('false_zero',false,c>EPS)
            binary('miss_zero',missed,c>EPS)
            rate('sign_numerical_gap',sum(plus!=(normalized>1e-5)),8)
            rate('signed_mean_high',normalized[high].sum(),high.sum())
            if arm in ('receipt','receipt_strict'):
                rate('receipt_hit',sum(receipt&trig),8)
                rate('receipt_false',sum(~receipt&trig),8)
                rate('receipt_miss',sum(receipt&~trig),8)
                rate('receipt_precision',sum(receipt&trig),sum(trig))
                rate('receipt_recall',sum(receipt&trig),sum(receipt))
            for metric,sel,ref in [('same_g_rank_c',(dg==0)&(dc!=0),dc),
                                  ('same_c_rank_g',(dc==0)&(dg!=0)&(c[left]>EPS),dg),
                                  ('conflict_safe',(dc*dg)<0,dg),('same_direction',(dc*dg)>0,dc)]:
                binary(metric,(1+directions*ref)*.5,sel)
    return out


def estimates(per_task):
    data=np.array(list(per_task.values()))
    n=len(data)
    obs=data.sum(axis=0)
    # Same task draws for every arm and the baseline; estimate paired differences.
    weights=np.random.default_rng(291126).multinomial(n,np.full(n,1/n),size=1000)
    samples=(weights@data.reshape(n,-1)).reshape((1000,)+obs.shape)
    def divide(a):
        return np.divide(a[...,0],a[...,1],out=np.full(a.shape[:-1],np.nan),where=a[...,1]>0)
    point=divide(obs)
    boot=divide(samples)
    def parts(value,interval):
        v=interval[np.isfinite(interval)]
        if not np.isfinite(value):return None
        return [round(value,6),*[round(x,6) for x in np.quantile(v,[.025,.975])]]
    result={}
    for i,src in enumerate(SOURCES):
        result[src]={}
        for j,arm in enumerate(ARMS):
            measures={}
            for k,metric in enumerate(METRICS):
                xy=obs[i,j,k]
                measures[metric]={'total':xy.tolist(),'rate':parts(point[i,j,k],boot[:,i,j,k]),
                    'vs_product':parts(point[i,j,k]-point[i,1,k],boot[:,i,j,k]-boot[:,i,1,k])}
            result[src][arm]=measures
    return result


def nondominated(dev):
    names=[a for a in ARMS if a in ('product',) or a.startswith(('progressive','fixed','low_only'))]
    vectors=np.array([[dev['judge'][name][k]['rate'][0]*sign for k,sign in OBJECTIVES.items()] for name in names])
    return [name for i,name in enumerate(names) if not any(np.all(v>=vectors[i]) and np.any(v>vectors[i]) for v in vectors)]


def digest():
    return {p:hashlib.sha256((HERE/p).read_bytes()).hexdigest() for p in ('replay.py','inputs.py','reward.py','predictions.md')}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('dev','valid'))
    stage=p.parse_args().stage
    split=split_ids(); names=['dev'] if stage=='dev' else ['valid_r','valid_u']
    if stage=='valid':
        freeze=json.loads((HERE/'freeze.json').read_text());assert freeze['code_sha256']==digest()
    groups,skips=collect(set.union(*(split[k] for k in names)))
    data=defaultdict(dict)
    info=defaultdict(lambda:defaultdict(int)); any_receipt=defaultdict(set)
    for (_,task),rows in sorted(groups.items()):
        part=next(n for n in names if task in split[n])
        for label in (part,part+'/'+rows[0].domain):
            if label==part:values=track(rows)
            data[label][task]=data[label].get(task,0)+values
            info[label]['groups']+=1
            info[label]['receipt_rows']+=sum(r.oracle.filled for r in rows)
            if any(r.oracle.filled for r in rows):any_receipt[label].add(task)
    results={}
    for label,values in data.items():
        info[label]['tasks']=len(values);info[label]['receipt_tasks']=len(any_receipt[label])
        results[label]=estimates(values)
    output={'skips':skips,'info':info,'strata':results}
    (HERE/f'{stage}.json').write_text(json.dumps(output,sort_keys=True,allow_nan=False)+'\n')
    if stage=='dev':
        pareto=nondominated(results['dev'])
        freeze={'pareto':pareto,'anchors':['product','progressive50'],'objectives':OBJECTIVES,
                'primary':sorted(set(pareto+['product','progressive50'])),'code_sha256':digest()}
        (HERE/'freeze.json').write_text(json.dumps(freeze,indent=2)+'\n')
        print(freeze)
    print(dict(info),skips)


if __name__=='__main__':main()
