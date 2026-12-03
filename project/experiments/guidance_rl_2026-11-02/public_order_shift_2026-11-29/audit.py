"""Post-score diagnostics, resampling whole tasks (including all their windows)."""
from itertools import combinations
import numpy as np
from public_score import visible,public_task,observations,roles_for
from io_local import *
from directions import control,sign
from scorecards import metrics,limit_to_quota,tally
from binding import score_bound

def ci(groups):
    cols=('pair_n','pair_called','pair_correct','pair_different','hit_pos','adv_pos','hit_neg','adv_neg')
    arms=('public','breadth_quota','length_quota','old_quota','count_quota')
    tasks=sorted({t for t,_ in groups})
    a=np.array([[[sum(stats[arm].get(col,0) for t2,stats in groups if t2==t) for col in cols] for arm in arms] for t in tasks])
    rng=np.random.default_rng(20261129)
    weights=rng.multinomial(len(tasks),np.full(len(tasks),1/len(tasks)),size=5000)
    res=np.einsum('bt,tac->bac',weights,a)
    def quant(x):
        v=x[np.isfinite(x)]
        return np.quantile(v,[.025,.975]).tolist() if len(v) else None
    with np.errstate(invalid='ignore',divide='ignore'):
        p=res[:,0,:]
        result={name:quant(p[:,i]/p[:,j]) for name,i,j in [('precision',2,1),('coverage',1,0),('recovery',2,3),('positive',4,5),('negative',6,7)]}
        for i,k in enumerate(arms[1:],1):result['recovery_minus_'+k]=quant((p[:,2]-res[:,i,2])/p[:,3])
    return result

def run():
    report=read(HERE/'results_confirm.json')
    chosen=report['method'];name=chosen.split('/')[0]
    pub={r['run']:r for r in read(HERE/'public_confirm.json')}
    labels={r['run']:r['labels']['original'] for r in read(HERE/'native_confirm.json')}
    src={r['run']:r for r in manifest('confirm')}
    old={}; best={}; subsets=defaultdict(Counter);old_results=defaultdict(Counter)
    book=read(HERE/'book_confirm.json')
    for rid,s in src.items():old[rid]=score_bound(public_task(s['task'])[0],visible(s))
    for b in book:
        ids=b['ids'];c=[labels[i]['C'] for i in ids];r=[labels[i]['R'] for i in ids]
        pred=b['pred']['original/'+chosen];public_pairs=pred['pairs']
        for k in ('S','O','M','B','T','G'):
            vals=[old[i][k] for i in ids]
            for arm,dec in [(k,control(vals)),(k+'_quota',limit_to_quota(vals,pred,ids))]:old_results[arm].update(metrics(dec,c,r))
        for (i,j),p in zip(combinations(range(8),2),public_pairs):
            pair=[ids[i],ids[j]];a,z=[pub[n] for n in pair];y=sign(r[i]-r[j])
            bounds=[x['views']['original'][name] for x in (a,z)]
            for cond,key in [(bounds[0]==bounds[1],'identical_proxy'),(a['breadth']==z['breadth'],'same_breadth'),(a['count']==z['count'],'same_calls'),(max(a['length'],z['length'])<=1.2*min(a['length'],z['length']),'length_within_20pct')]:
                if cond:tally(subsets[key],p,y,'pair')
            failures=[k for cond,k in [(p!=0 and y==-p,'reversal'),(p!=0 and y==0,'false_tiebreak'),(bounds[0]==bounds[1] and y!=0,'collision')] if cond]
            for key in failures:
                rank=(a['count']+z['count'],max(a['count'],z['count']),tuple(pair))
                if key in best and best[key][0]<=rank:continue
                detail=[]
                for rid,v in zip(pair,bounds):
                    row=src[rid];actions=visible(row);goal,tab,_=public_task(row['task']);levels=roles_for(actions,tab,'original')
                    items=observations(goal,actions)
                    detail.append({'run':rid,'archive':row['file'],'count':len(actions),'proxy':v,'native':labels[rid],
                      'bound_units':[{'tool':u['tool'],'source_sequences':[actions[h]['sequence_num'] for h in u['sources']],'permissions':[levels[h] for h in u['sources']]} for u in items],
                      'receipt_heads':[str(ac['tool_result'] or '').split('\n')[0][:105] for ac in actions]})
                best[key]=(rank,{'task':b['task'],'step':b['step'],'truth':y,'prediction':p,'runs':detail})
    intervals={}
    for w in [0,1,2,3,4]:
        entries=[(b['task'],report['task_step'][b['task']+'/'+str(b['step'])]) for b in book if not w or b['window']==w]
        intervals[str(w)]=ci(entries)
    save('diagnostics.json',{'examples':{k:v for k,(_,v) in best.items()},'subsets':subsets,'previous_public':old_results,'bootstrap':intervals})
if __name__=='__main__':run()
