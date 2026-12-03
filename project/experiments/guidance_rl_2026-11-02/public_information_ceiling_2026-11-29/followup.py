"""Post-hoc weight ceiling, forward-only repetition, and actor counterfactual audit."""
import numpy as np
from collections import Counter,defaultdict
from study import *

def run(group):
    book=read_local('book_'+group+'.json')
    views={r['run']:r for r in read_local('views_'+group+'.json')}
    labels={r['run']:r for r in json.loads((OLD/f'native_{group}.json').read_text())}
    by=defaultdict(list)
    for b in book:by[b['task']].append(b)
    gc=defaultdict(Counter);trans=Counter();per={};forward=defaultdict(Counter);sample={}
    oracle_by_task={}
    for t,bs in by.items():
        bs.sort(key=lambda b:b['window']);grp=[];ct=defaultdict(Counter)
        prior=[]
        for b in bs:
            ids=b['ids'];native=lambda i,a:labels[i]['labels'][a]['R']
            grp.append([(tuple(tuple(v) for v in views[i]['goal']),native(i,'original')) for i in ids])
            for lev in LEVELS:
                # Recoding all actors by a bijection must preserve exact within-group equality.
                for i,j in combinations(ids,2):
                    orig=key(views[i]['layers'],lev,i)==key(views[j]['layers'],lev,j)
                    rot=key(views[i]['rotated'],lev,i)==key(views[j]['rotated'],lev,j)
                    assert orig==rot
                    if orig:
                        trans[lev+'_same']+=1;trans[lev+'_same_rotated_unequal']+=sign(native(i,'rotate')-native(j,'rotate'))!=0
                if not prior:continue
                train=[(key(views[i]['layers'],lev,i),native(i,'original')) for i in prior]
                for n in (False,True):
                    scores=[predict(train,key(views[i]['layers'],lev,i),n) for i in ids]
                    c=forward[lev+('_near' if n else '_exact')]
                    for (i,j),(u,v) in zip(combinations(ids,2),combinations(scores,2)):
                        hit=u is not None and v is not None;c['both_seen']+=hit
                        tally(c,sign(u-v) if hit else 0,sign(native(i,'original')-native(j,'original')))
            for idx,(i,j) in enumerate(combinations(ids,2)):
                p=b['blind']['goal'][idx];alt=b['blind']['rot_goal'][idx]
                y=sign(native(i,'original')-native(j,'original'));z=sign(native(i,'rotate')-native(j,'rotate'))
                for k,v,w in [('public',p,y),('rotated',alt,z),('static_on_rotated',p,z)]:tally(ct[k],v,w)
                trans['truth_changed']+=y!=z;trans['prediction_changed']+=p!=alt
                trans['changed_to_correct_direction']+=y!=z and p!=alt and alt==z and z!=0
                if p!=0 and p==-y:
                    rank=(views[i]['calls']+views[j]['calls'],max(views[i]['calls'],views[j]['calls']),i,j)
                    if not sample or rank<sample['rank']:
                        sample={'rank':rank,'task':t,'step':b['step'],'ids':[i,j],'goal':[views[i]['goal'],views[j]['goal']],
                          'gold':[labels[h]['labels']['original'] for h in (i,j)],'p':p,'y':y}
            prior.extend(ids)
        oracle_by_task[t]={}
        for k,ties in [('direction',False),('all',True)]:
            o=optimum(grp,ties);gc[k].update(o);oracle_by_task[t][k]=o
        per[t]=ct
    rng=np.random.default_rng(20261129);mat=np.array([[v['public'][k] for k in ('pairs','different','called','correct')] for v in per.values()])
    sums=mat[rng.integers(len(mat),size=(5000,len(mat)))].sum(axis=1)
    ci={}
    for k,i,j in [('coverage',2,0),('recovery',3,1),('precision',3,2)]:
        ok=sums[:,j]>0;ci[k]=np.quantile(sums[ok,i]/sums[ok,j],[.025,.975]).tolist()
    role=defaultdict(Counter)
    for v in per.values():
        for k,c in v.items():role[k].update(c)
    write('followup_'+group+'.json',{'goal_oracle':gc,'per_task_oracle':oracle_by_task,'pareto_ci':ci,'role':role,'transitions':trans,'forward':forward,'shortest_pareto_reversal':sample})
if __name__=='__main__':run(sys.argv[1])
