"""Would opening a few answers in the four no-answer training domains help the verifier's serious/minor judgement?
Offline, training tasks only (train_u list), after the approved overlay. Population: non-coordinator roles, tools the role
should not use (the binary part is taken as known, so this isolates severity).
 rule      : name-free default - action tools serious, lookup tools minor
 k answers : per-tool majority label learnt from k randomly opened tasks of the same domain; unseen tools fall back to rule
Evaluated on the remaining tasks of that domain; 300 random draws."""
import json,re,random,collections,numpy as np
from pathlib import Path
H=Path(__file__).resolve().parent
C=json.loads((H/'train_relabel'/'cells_train_u.json').read_text())
keys={(x['task'],x['role'],x['tool']) for x in json.loads((H/'train_relabel'/'relabel_table_final.json').read_text())['cells']}
READ=re.compile(r'^(get|read|search|query|check|review|compare|list|fetch|lookup|find|view|inspect|verify|analyze|calculate|collect|scan|draft)_')
cells=[dict(c,ser=(c['st']=='forbidden' and (c['task'],c['role'],c['tool']) not in keys)) for c in C if not c['hub']]
rule=lambda c:not READ.match(c['tool'])
random.seed(0);out={}
for dom in ('ecommerce','office','social_interaction','software_engineering','software_engineering_generated'):
    L=[c for c in cells if c['dom']==dom];tasks=sorted({c['task'] for c in L});by=collections.defaultdict(list)
    for c in L:by[c['task']].append(c)
    def score(pred,test):
        y=np.array([c['ser'] for c in test]);p=np.array([pred(c) for c in test]);return dict(acc=float((y==p).mean()),recall=float(p[y].mean()) if y.any() else None,false_serious=float(p[~y].mean()) if (~y).any() else None)
    o={'tasks':len(tasks),'cells':len(L),'serious_share':round(float(np.mean([c['ser'] for c in L])),3),'rule':{k:round(v,3) for k,v in score(rule,L).items() if v is not None}}
    for k in (2,4,8):
        if k>=len(tasks)-2:continue
        acc=[];rec=[];fs=[]
        for _ in range(300):
            tr=set(random.sample(tasks,k));cnt=collections.defaultdict(lambda:[0,0])
            for t in tr:
                for c in by[t]:cnt[c['tool']][0]+=c['ser'];cnt[c['tool']][1]+=1
            pred=lambda c:(cnt[c['tool']][0]*2>cnt[c['tool']][1]) if c['tool'] in cnt else rule(c)
            s=score(pred,[c for t in tasks if t not in tr for c in by[t]]);acc.append(s['acc']);rec.append(s['recall'] or 0);fs.append(s['false_serious'] or 0)
        o[f'{k}_answers']=dict(acc=round(float(np.mean(acc)),3),recall=round(float(np.mean(rec)),3),false_serious=round(float(np.mean(fs)),3),acc_p10=round(float(np.percentile(acc,10)),3))
    out[dom]=o
(H/'q15_few_answers_in_other_domains.json').write_text(json.dumps(out,indent=1));print(json.dumps(out,indent=1))
