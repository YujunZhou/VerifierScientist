"""Free: is the residual knowledge a small per-domain role-by-tool habit? Leave-one-task-out on the labeled domains (all 60 tasks).
prior = majority decision for the same (domain, role, tool) in the OTHER tasks. Also learning curve: prior built from k random other tasks."""
from data2 import *
import random
recs=TIER['design'];g,n=gold_pairs(recs);dom={r['task_id']:r['domain'] for r in recs};DR=tables()
bytask=collections.defaultdict(dict)
for (t,ro,to),v in g.items():bytask[t][(ro,to)]=v!='ok'
tab={k:maj(cells(DR,k[0])[k[1:]])!='assigned' for k in g}
def evalp(k=None,seed=0,mode='prior'):
    rnd=random.Random(seed);c=collections.Counter()
    for t in bytask:
        others=[u for u in bytask if u!=t and dom[u]==dom[t]]
        if k is not None:others=rnd.sample(others,min(k,len(others)))
        pr=collections.defaultdict(list)
        for u in others:
            for p,v in bytask[u].items():pr[p].append(v)
        for p,v in bytask[t].items():
            tv=tab[(t,)+p]
            if p in pr and len(pr[p])>=1:
                pv=sum(pr[p])*2>len(pr[p]);pure=len(set(pr[p]))==1;c['covered']+=1
                pred=pv if mode=='prior' else (pv if pure and len(pr[p])>=2 else tv) if mode=='hybrid' else tv
            else:pred=tv
            c['right']+=pred==v;c['n']+=1;c[(dom[t],'right')]+=pred==v;c[(dom[t],'n')]+=1
    return round(c['right']/c['n'],3),round(c['covered']/c['n'],3),{d:round(c[(d,'right')]/c[(d,'n')],3) for d in ('finance','daily_life')}
print('pairs',len(g),'tasks',len(bytask));print('table only',evalp(mode='table'))
print('prior where available else table (all other tasks)',evalp());print('hybrid: prior only when unanimous over >=2 tasks, else table',evalp(mode='hybrid'))
for k in (1,2,4,8,16):
    a=[evalp(k,s)[0] for s in range(5)];h=[evalp(k,s,'hybrid')[0] for s in range(5)];print('k other tasks',k,'prior-else-table',round(sum(a)/5,3),'hybrid',round(sum(h)/5,3))
# how consistent is the decision for the same (domain, role, tool) across tasks?
d=collections.defaultdict(list)
for (t,ro,to),v in g.items():d[(dom[t],ro,to)].append(v!='ok')
m=[x for x in d.values() if len(x)>=3];print('role-tool combos seen in >=3 tasks',len(m),'always same decision',sum(len(set(x))==1 for x in m),'mean agreement with majority',round(sum(max(sum(x),len(x)-sum(x)) for x in m)/sum(len(x) for x in m),3))
