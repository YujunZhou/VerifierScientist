import json,sys,collections
from pathlib import Path
from guidance_rl.core import evaluate,paired_interval,pool_replicates
from guidance_rl.data import load_calibration
RUN=Path('/groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02/adaptive28_2026-11-04');V=RUN/'offline_gate_review_2026-11-08';OUT=V/'rule_ledger_2026-11-12';O2=V/'round2_2026-11-17'
cfg=json.load(open(RUN/'training_config_v5.json'));split=json.load(open(cfg['prepared']+'/split.json'));P='aligned_v2'
done=json.load(open(RUN/'run/continuation_14_ce190952b2/calibration_21/complete.json'));allrec=load_calibration(Path(done['attempt'])/'audit',split,n=8)
A=[r for r in allrec if r['task_id'] in split['confirm']];B=json.load(open(OUT/'other4_records.json'));SETS={'A':A,'B':B};ids={r['traj_id'] for r in A}
st=json.load(open(V/'validation_step21_confirm_predictions.json'));f=lambda ps:[{k:v for k,v in p.items() if k in ids} for p in ps]
L=lambda pre:[json.load(open(OUT/f'{pre}_rep{i}.json')) for i in range(3)]
ARMS={'none':{'A':f(st['no_guidance']),'B':L('plain_none_B')},'rules':{'A':f(st['rules']),'B':L('plain_rules_B')},'core':{s:L(f'Y4_core_{s}') for s in SETS},
      'map_only':{s:L(f'Y3_maponly_{s}') for s in SETS},'rules_plus_map':{s:L(f'Y3_taskmap_{s}') for s in SETS}}
def summ(recs,pr):
    pooled,pp=pool_replicates(recs,pr);m=evaluate(pooled,pp,protocol=P);pc=m['per_code'];k=len(pr)
    return {'f1':round(m['sar_related_f1'],4),'pair':None if m['pair_acc'] is None else round(m['pair_acc'],4),'mae':round(m['mae'],4),'per_code':{c:(round(pc[c]['tp']/k,1),round(pc[c]['fp']/k,1),None if pc[c]['recall'] is None else round(pc[c]['recall'],3),None if pc[c]['precision'] is None else round(pc[c]['precision'],3)) for c in pc}}
def diff(recs,a,b,n=500):
    pooled,pa=pool_replicates(recs,a);_,pb=pool_replicates(recs,b);o={}
    for m in ('sar_related_f1','pair_acc','mae'):
        x=evaluate(pooled,pa,protocol=P)[m];y=evaluate(pooled,pb,protocol=P)[m]
        if x is None or y is None:continue
        iv=paired_interval(pooled,pa,pb,metric=m,n_boot=n,seed=0,protocol=P);o[m]=(round(x-y,4),[round(z,4) for z in iv])
    return o
