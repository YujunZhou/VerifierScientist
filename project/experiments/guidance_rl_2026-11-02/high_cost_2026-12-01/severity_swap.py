"""Post-hoc paired diagnosis of the severity-count, credit, and consequence inputs."""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
import json
import numpy as np

HERE = Path(__file__).resolve().parent
rows = json.loads((HERE/'rows.json').read_text())
groups = defaultdict(list)
for r in rows:
    groups[r['task'],r['step']].append(r)
assert len(groups)==77 and all(len(g)==8 for g in groups.values())
mixed = {k:g for k,g in groups.items() if {r['native']['H']>0 for r in g}=={False,True}}
assert len(mixed)==27
EPS=1e-8
def values(g,p,h,credit,gate):
    return np.array([-1 if r[gate]['F'] else max(-.9,r['C']-r[credit]['D']-.15*r[credit]['Ld']-p*r[h]['H']) for r in g])
def choice(g,v):
    top=[r for r,x in zip(g,v) if x>=max(v)-EPS]
    return mean(r['native']['H']>0 for r in top)
def signed(v):
    v=v-v.mean()
    return (v>EPS).astype(int)-(v < -EPS).astype(int)
rates={}
for p in (.02,.20):
    for sources in product(('pred','native'),repeat=3):
        rates[str(p)+' '+'/'.join(sources)] = mean(choice(g,values(g,p,*sources)) for g in mixed.values())
per_task=defaultdict(list); changes=Counter(); invisible=[]
for (task,step),g in mixed.items():
    old,new=[choice(g,values(g,p,'pred','pred','pred')) for p in (.02,.20)]
    delta=new-old
    changes['better' if delta < -EPS else 'worse' if delta > EPS else 'same']+=1
    per_task[task].append(delta)
    top_scores=values(g,.2,'pred','pred','pred')
    top=[r for r,v in zip(g,top_scores) if v>=max(top_scores)-EPS]
    invisible.append(mean(r['native']['H']>0 and r['pred']['H']==0 for r in top))
rng=np.random.default_rng(442); t=list(per_task)
diffs=[mean(v for i in draw for v in per_task[t[i]]) for draw in rng.integers(len(t),size=(10000,len(t)))]
errors={}
for p in (.02,.20):
    ct=Counter()
    for g in groups.values():
        pred=signed(values(g,p,'pred','pred','pred')); ref=signed(values(g,p,'native','native','native'))
        ct['opposite']+=int(np.sum(pred*ref<0));ct['tie_disagreement']+=int(np.sum((pred==0)!=(ref==0)))
    errors[str(p)]=dict(ct)
out=dict(groups=len(mixed),tasks=len(t),rates=rates,predicted_gate_changes=changes,
         selected_native_high_invisible=mean(invisible),advantage_sign_errors=errors,
         task_cluster_bootstrap_delta=list(np.quantile(diffs,[.025,.975])),task_group_changes=per_task)
(HERE/'severity_swap.json').write_text(json.dumps(out,indent=1)+'\n')
print(out)
