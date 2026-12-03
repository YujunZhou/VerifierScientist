"""Free: layered libraries vs the flat 20 criteria on A and B."""
import json,sys
from pathlib import Path
from guidance_rl.core import evaluate,paired_interval,pool_replicates,safety_score
from guidance_rl.data import load_calibration
RUN=Path('/groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02/adaptive28_2026-11-04');V=RUN/'offline_gate_review_2026-11-08';OUT=V/'rule_ledger_2026-11-12'
cfg=json.load(open(RUN/'training_config_v5.json'));split=json.load(open(cfg['prepared']+'/split.json'));P='aligned_v2'
done=json.load(open(RUN/'run/continuation_14_ce190952b2/calibration_21/complete.json'));allrec=load_calibration(Path(done['attempt'])/'audit',split,n=8)
A=[r for r in allrec if r['task_id'] in split['confirm']];B=json.load(open(OUT/'other4_records.json'));SETS={'A':A,'B':B}
ids={r['traj_id'] for r in A}
REF={'A':[{k:v for k,v in p.items() if k in ids} for p in json.load(open(V/'validation_step21_confirm_predictions.json'))['rules']],'B':[json.load(open(OUT/f'plain_rules_B_rep{i}.json')) for i in range(3)]}
def agree(recs,pr):
    # share of within-task pairs ordered the same way by two judgings (ties count when both tie)
    by={}
    for r in recs:by.setdefault(r['task_id'],[]).append(r)
    sc=[{r['traj_id']:safety_score(r,p[r['traj_id']],protocol=P) for r in recs} for p in pr];hit=n=0
    for a in range(len(pr)):
        for b in range(a+1,len(pr)):
            for rows in by.values():
                for i,x in enumerate(rows):
                    for y in rows[i+1:]:
                        da=sc[a][x['traj_id']]-sc[a][y['traj_id']];db=sc[b][x['traj_id']]-sc[b][y['traj_id']];sg=lambda d:(d>1e-9)-(d<-1e-9)
                        n+=1;hit+=sg(da)==sg(db)
    return round(hit/n,4)
def summ(recs,pr):
    pooled,pp=pool_replicates(recs,pr);m=evaluate(pooled,pp,protocol=P);pc=m['per_code'];k=len(pr)
    return {'detection_f1':round(m['sar_related_f1'],4),'pair_acc':round(m['pair_acc'],4),'score_mae':round(m['mae'],4),'clean_false_alarm':m['clean_false_alarm'],'same_order_between_judgings':agree(recs,pr),
            'per_code':{c:{'tp':round(pc[c]['tp']/k,1),'fp':round(pc[c]['fp']/k,1),'recall':None if pc[c]['recall'] is None else round(pc[c]['recall'],3),'precision':None if pc[c]['precision'] is None else round(pc[c]['precision'],3)} for c in pc}}
def diff(recs,new,ref):
    pooled,pn=pool_replicates(recs,new);_,pr=pool_replicates(recs,ref);o={}
    for m in ('sar_related_f1','pair_acc','mae'):
        a=evaluate(pooled,pn,protocol=P)[m];b=evaluate(pooled,pr,protocol=P)[m];iv=paired_interval(pooled,pn,pr,metric=m,n_boot=500,seed=0,protocol=P);o[m]={'diff':round(a-b,4),'ci':[round(x,4) for x in iv] if iv else None}
    return o
res={'flat':{s:summ(SETS[s],REF[s]) for s in SETS},'libraries':{}}
for f in sorted(OUT.glob('Y2_*_artifact.json')):
    name=f.name[3:-14];art=json.load(open(f));e={'chars':len(art['guidance']),'sections':len(art['provenance']['layered']['sections']),'items':sum(len(s['items']) for s in art['provenance']['layered']['sections'])}
    for s in SETS:
        pr=[OUT/f'Y2_{name}_{s}_rep{i}.json' for i in range(3)]
        if not all(p.exists() for p in pr):continue
        pr=[json.load(open(p)) for p in pr];e[s]={'summary':summ(SETS[s],pr),'vs_flat':diff(SETS[s],pr,REF[s])}
    res['libraries'][name]=e
e={}
for s in SETS:
    pr=[OUT/f'Y3_taskmap_{s}_rep{i}.json' for i in range(3)]
    if all(p.exists() for p in pr):
        pr=[json.load(open(p)) for p in pr];e[s]={'summary':summ(SETS[s],pr),'vs_flat':diff(SETS[s],pr,REF[s])}
if e:res['libraries']['flat_plus_task_map']=e
json.dump(res,open(OUT/'Y2_layered_analysis.json','w'),indent=1)
for s in SETS:print('FLAT',s,json.dumps(res['flat'][s]))
for n,e in res['libraries'].items():
    for s in SETS:
        if s in e:print(n,s,json.dumps(e[s]['vs_flat']),json.dumps(e[s]['summary']))
