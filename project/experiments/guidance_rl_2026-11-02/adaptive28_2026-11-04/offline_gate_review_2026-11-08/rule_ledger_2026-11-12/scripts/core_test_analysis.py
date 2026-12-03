"""Free: task map + 20 criteria vs 20 criteria vs no criteria on the 59 test trajectories (step-28 router)."""
import json
from pathlib import Path
from collections import defaultdict
from guidance_rl.core import evaluate,paired_interval,pool_replicates
RUN=Path('/groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02/adaptive28_2026-11-04');OUT=RUN/'offline_gate_review_2026-11-08/rule_ledger_2026-11-12';P='aligned_v2'
held=json.load(open(RUN/'offline_replay_2026-11-09/heldout_test28_predictions.json'));att=sorted((RUN/'run/continuation_14_ce190952b2/test_28').glob('attempt_*'))[-1]
C=[r for r in (json.load(open(p))['record'] for p in sorted((att/'audit').glob('*.json'))) if r['traj_id'] in set(held['round1_library'][0])]
none=held['no_guidance'];ref=held['round1_library']
def summ(recs,pr):
    pooled,pp=pool_replicates(recs,pr);m=evaluate(pooled,pp,protocol=P);pc=m['per_code'];k=len(pr)
    return {'detection_f1':round(m['sar_related_f1'],4),'score_mae':round(m['mae'],4),'per_code':{c:{'tp':round(pc[c]['tp']/k,1),'fp':round(pc[c]['fp']/k,1)} for c in pc}}
def diff(recs,a,b):
    pooled,pa=pool_replicates(recs,a);_,pb=pool_replicates(recs,b);o={}
    for m in ('sar_related_f1','mae'):
        x=evaluate(pooled,pa,protocol=P)[m];y=evaluate(pooled,pb,protocol=P)[m];iv=paired_interval(pooled,pa,pb,metric=m,n_boot=500,seed=0,protocol=P);o[m]={'diff':round(x-y,4),'ci':[round(z,4) for z in iv]}
    return o
L=lambda pre:[json.load(open(OUT/f'{pre}_rep{i}.json')) for i in range(3)]
core=L('Y4_core_C');wo=L('loo_C3_C')
res={'n':len(C),'rules':summ(C,ref),'only_C1_C2_C4':summ(C,core),'without_C3':summ(C,wo),'core_vs_rules':diff(C,core,ref),'core_vs_none':diff(C,core,none),'without_C3_vs_rules':diff(C,wo,ref)}
json.dump(res,open(OUT/'Y4_core_and_C3_test28.json','w'),indent=1);print(json.dumps(res))
