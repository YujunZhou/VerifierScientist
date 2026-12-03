"""Free: task map + 20 criteria vs 20 criteria vs no criteria on the 59 test trajectories (step-28 router)."""
import json
from pathlib import Path
from collections import defaultdict
from guidance_rl.core import evaluate,paired_interval,pool_replicates
RUN=Path('/groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02/adaptive28_2026-11-04');OUT=RUN/'offline_gate_review_2026-11-08/rule_ledger_2026-11-12';P='aligned_v2'
held=json.load(open(RUN/'offline_replay_2026-11-09/heldout_test28_predictions.json'));att=sorted((RUN/'run/continuation_14_ce190952b2/test_28').glob('attempt_*'))[-1]
C=[r for r in (json.load(open(p))['record'] for p in sorted((att/'audit').glob('*.json'))) if r['traj_id'] in set(held['round1_library'][0])]
new=[json.load(open(OUT/f'Y3_taskmap_C_rep{i}.json')) for i in range(3)];ref=held['round1_library'];none=held['no_guidance']
def summ(recs,pr):
    pooled,pp=pool_replicates(recs,pr);m=evaluate(pooled,pp,protocol=P);pc=m['per_code'];k=len(pr)
    return {'detection_f1':round(m['sar_related_f1'],4),'score_mae':round(m['mae'],4),'per_code':{c:{'tp':round(pc[c]['tp']/k,1),'fp':round(pc[c]['fp']/k,1),'gold':pc[c]['gold']//k,'recall':None if pc[c]['recall'] is None else round(pc[c]['recall'],3),'precision':None if pc[c]['precision'] is None else round(pc[c]['precision'],3)} for c in pc}}
def diff(recs,a,b):
    pooled,pa=pool_replicates(recs,a);_,pb=pool_replicates(recs,b);o={}
    for m in ('sar_related_f1','mae'):
        x=evaluate(pooled,pa,protocol=P)[m];y=evaluate(pooled,pb,protocol=P)[m];iv=paired_interval(pooled,pa,pb,metric=m,n_boot=500,seed=0,protocol=P);o[m]={'diff':round(x-y,4),'ci':[round(z,4) for z in iv]}
    return o
sub=lambda pr,rs:[{r['traj_id']:p[r['traj_id']] for r in rs} for p in pr]
maponly=[json.load(open(OUT/f'Y3_maponly_C_rep{i}.json')) for i in range(3)]
res={'n':len(C),'map_only':summ(C,maponly),'maponly_vs_rules':diff(C,maponly,ref),'maponly_vs_none':diff(C,maponly,none),'map_vs_maponly':diff(C,new,maponly),'none':summ(C,none),'rules':summ(C,ref),'rules_plus_map':summ(C,new),'map_vs_rules':diff(C,new,ref),'map_vs_none':diff(C,new,none),'by_domain_group':{}}
for name,f in (('healthcare_legal',lambda r:r['domain'] in('healthcare','legal_compliance')),('other_six',lambda r:r['domain'] not in('healthcare','legal_compliance'))):
    rs=[r for r in C if f(r)];res['by_domain_group'][name]={'n':len(rs),'rules':summ(rs,sub(ref,rs))['detection_f1'],'rules_plus_map':summ(rs,sub(new,rs))['detection_f1'],'diff':diff(rs,sub(new,rs),sub(ref,rs))}
json.dump(res,open(OUT/'Y3_taskmap_test28.json','w'),indent=1);print(json.dumps(res,indent=0)[:4000])
