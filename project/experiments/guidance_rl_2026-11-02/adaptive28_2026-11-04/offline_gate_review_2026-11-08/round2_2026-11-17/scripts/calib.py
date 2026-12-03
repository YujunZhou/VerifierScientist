"""Free: learning curve for calibrating only the uncertain layers with k labeled tasks of the same domain (labeled domains, leave-one-task-out, 20 random draws per k)."""
from layers import *
import random
recs=TIER['design'];g,n=gold_pairs(recs);dom={r['task_id']:r['domain'] for r in recs};info={}
for k,gv in g.items():
    ls=[{(x['role'],x['tool']):x for x in T[k[0]]}.get(k[1:]) for T in G if k[0] in T];ls=[x for x in ls if x]
    flag=sum(x['status']!='assigned' for x in ls)*2>=len(ls);gr=collections.Counter(x['ground'] for x in ls).most_common(1)[0][0];info[k]=(flag,layer(gr,k[2]),gv!='ok')
tasks=sorted({k[0] for k in info});UNC=('L3 default, reading tool','L4 inferred need')
def run(kk,seed,minagree=2,rule='unanimous'):
    rnd=random.Random(seed);c=collections.Counter()
    for t in tasks:
        oth=[u for u in tasks if u!=t and dom[u]==dom[t]];oth=rnd.sample(oth,min(kk,len(oth)));pr=collections.defaultdict(list)
        for k,(f,la,v) in info.items():
            if k[0] in oth:pr[k[1:]].append(v)
        for k,(f,la,v) in info.items():
            if k[0]!=t:continue
            pred=f
            if la in UNC and len(pr[k[1:]])>=minagree:
                s=sum(pr[k[1:]])/len(pr[k[1:]])
                if rule=='unanimous' and s in (0,1):pred=bool(s);c['overridden']+=1
                if rule=='majority' and abs(s-.5)>=.25:pred=s>.5;c['overridden']+=1
            c['n']+=1;c['right']+=pred==v
            if la in UNC:c['un']+=1;c['uright']+=pred==v;c[(dom[t],'un')]+=1;c[(dom[t],'ur')]+=pred==v
    return c['right']/c['n'],c['uright']/c['un'],c['overridden']/c['un'],c[('finance','ur')]/c[('finance','un')],c[('daily_life','ur')]/c[('daily_life','un')]
for rule,ma in (('unanimous',2),('unanimous',1),('majority',2)):
    print(rule,'min labeled tasks sharing the pair',ma)
    for kk in (0,1,2,4,8,16,40):
        x=[run(kk,s,ma,rule) for s in range(20 if 0<kk<40 else 1)];m=[sum(v[i] for v in x)/len(x) for i in range(5)]
        print(f"   labeled tasks {kk:2d}: all pairs {m[0]:.3f} | uncertain layers {m[1]:.3f} (finance {m[3]:.3f}, daily life {m[4]:.3f}) | share of uncertain cells overridden {m[2]:.0%}")
