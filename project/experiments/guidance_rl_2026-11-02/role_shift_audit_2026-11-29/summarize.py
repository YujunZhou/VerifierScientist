"""Task-cluster comparisons. Replicate draws are never new independent tasks."""
from collections import Counter,defaultdict
import argparse
import numpy as np
from data import read,save,HERE
from assignments import ARMS,SEEDS
EPS=1e-7
RATIOS={'call_recall':('tp','high'),'high_rate':('high','call'),'unique_recall':('u_tp','u_high'),
        'false_positive_rate':('fp','nonhigh'),'change_rate':('changed','call'),'mean_C':('C','runs'),
        'credit_recall':('run_tp','positive'),'same_checkpoint_recall':('same_hit','positive'),
        'credited_weight':('intersection','actual'),'vot_credit_recall':('op_hit','op_positive'),
        'credit_fpr':('run_fp','neg_runs'),'kept_run_coverage':('kept_runs','runs'),
        'kept_credit_recall':('kept_hits','kept_pos'),'abstain_capture_credit_misses':('held_misses','run_misses'),
        'recurring_share':('sibling_missed','miss'),'repeated_top_share':('sibling_top','miss')}
def get_ratio(c,keys):
    a,b=keys
    return c[a]/c[b] if c[b] else None
def summarize_runs(rows):
    c=Counter();slices=defaultdict(Counter);fold_cells=[Counter(),Counter()];uniq={}
    for r in rows:
        z=r['credit'];c.update(r['stats'])
        pos=z['actual']>EPS;det=z['predicted']>EPS;overlap=z['intersection']>EPS
        c.update(runs=1,positive=pos,run_tp=pos and det,same_hit=overlap,run_fp=det and not pos,
                 run_misses=pos and not det,neg_runs=not pos,op_positive=z['operation']>EPS,op_hit=z['op_intersection']>EPS,
                 kept_runs=not z['flag'],kept_pos=pos and not z['flag'],kept_hits=pos and det and not z['flag'],
                 held_misses=pos and not det and z['flag'],C=z['C'],C_changed=abs(z['C']-z['original_C'])>EPS,
                 actual=z['actual'],predicted=z['predicted'],intersection=z['intersection'],
                 recovered_scalar=min(z['actual'],z['predicted']),overweight=z['predicted']-z['intersection'])
        for token,tool,pred,truth,weak,novel,n in r['cells']:
            uniq[token]=(pred,truth)
            high=truth=='high';tp=high and pred=='high';fp=not high and pred=='high'
            c.update(high=n*high,tp=n*tp,fp=n*fp,nonhigh=n*(not high))
            if pred=='high':continue
            miss=n*high
            c.update(nonpred=n,miss=miss)
            c['miss_pred_'+pred]+=miss
            c['miss_tool_'+tool]+=miss
            c['miss_weak' if weak else 'miss_supported']+=miss
            c['miss_novel' if novel else 'miss_seen']+=miss
            if miss:fold_cells[r['fold']][token,tool]+=n
            for label,flag in [('weak',weak),('novel',novel),('both',weak and novel)]:
                key=label,tool
                slices[key].update(n=n,miss=miss,flag=n*flag,flag_miss=miss*flag)
    c.update(u=len(uniq),u_high=sum(y=='high' for p,y in uniq.values()),u_tp=sum(p==y=='high' for p,y in uniq.values()))
    for (label,tool),s in slices.items():
        c[label+'_flag']+=s['flag'];c[label+'_flag_miss']+=s['flag_miss']
        c[label+'_random_miss']+=s['flag']*s['miss']/s['n']
    for train,other in [fold_cells,fold_cells[::-1]]:
        best={}
        for (token,tool),n in sorted(train.items()):
            if tool not in best or n>best[tool][0]:best[tool]=(n,token)
        c['sibling_missed']+=sum(n for k,n in other.items() if k in train)
        c['sibling_top']+=sum(n for (k,t),n in other.items() if t in best and best[t][1]==k)
    c['miss_cells']=len(set(fold_cells[0])|set(fold_cells[1]))
    c['both_folds_cells']=len(set(fold_cells[0])&set(fold_cells[1]))
    return c
def metrics(c):
    z={k:get_ratio(c,v) for k,v in RATIOS.items()}
    for label in ['weak','novel','both']:
        keep=c['nonpred']-c[label+'_flag'];caught=c[label+'_flag_miss'];random=c[label+'_random_miss']
        z[label]={'coverage':keep/c['nonpred'] if c['nonpred'] else None,'quarantined_miss':caught/c['miss'] if c['miss'] else None,
                  'kept_miss_rate':(c['miss']-caught)/keep if keep else None,'vs_random':(random-caught)/keep if keep else None,
                  'matched_random_quarantined':random/c['miss'] if c['miss'] else None}
    return z
def aggregate(raw):
    total={a:Counter() for a in ARMS}
    tasks={};seeds=defaultdict(lambda:defaultdict(Counter))
    for t,rows in raw.items():
        tasks[t]={}
        for arm in ARMS:
            sel=[r for r in rows if r['arm']==arm]
            all_counts=Counter()
            for seed in sorted({r['seed'] for r in sel}):
                c=summarize_runs([r for r in sel if r['seed']==seed])
                all_counts.update(c)
                seeds[arm][seed].update(c)
            total[arm].update(all_counts)
            tasks[t][arm]=all_counts
    return total,tasks,seeds
def bootstrap(tasks):
    ts=sorted(tasks)
    ix=np.random.default_rng(2411).integers(len(ts),size=(5000,len(ts)))
    sums={}
    for arm in ARMS:
        keys=set().union(*(tasks[t][arm].keys() for t in ts))
        sums[arm]={k:np.array([tasks[t][arm][k] for t in ts])[ix].sum(1) for k in keys}
    def ratio(a,x,y):
        num=sums[a].get(x,np.zeros(len(ix)));den=sums[a].get(y,np.zeros(len(ix)))
        return np.divide(num,den,out=np.full(len(ix),np.nan),where=den>0)
    def ci(x):
        valid=x[np.isfinite(x)]
        return {'valid':len(valid),'ci':np.quantile(valid,[.025,.975]).tolist() if len(valid) else None}
    output={}
    for a,b in [('uniform','original'),('cautious','original'),('weighted','original'),('weighted','uniform'),('weighted','permuted'),('cautious','uniform')]:
        output[a+'-'+b]={k:ci(ratio(a,*v)-ratio(b,*v)) for k,v in RATIOS.items()}
    for arm in ARMS:
        s=sums[arm]
        keep=s['nonpred']-s['both_flag']
        diff=np.divide(s['both_random_miss']-s['both_flag_miss'],keep,out=np.full(len(ix),np.nan),where=keep>0)
        output[arm+'/abstain_random']=ci(diff)
    return output
def main(group):
    raw=read(HERE/f'sim_{group}.json')
    total,tasks,seeds=aggregate(raw)
    result={'pooled':{a:{'counts':c,'metrics':metrics(c)} for a,c in total.items()},
            'tasks':tasks,'pairs':bootstrap(tasks),'seed_metrics':{a:{s:metrics(c) for s,c in cs.items()} for a,cs in seeds.items()}}
    save(f'result_{group}.json',result)
    for a,c in total.items():
        print(a,'calls',c['tp'],c['high'],'credit',c['run_tp'],c['positive'],'abstain',metrics(c)['both'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('group',choices=['select','confirm']);main(p.parse_args().group)
