"""Free: accuracy of the no-rules judge during training (steps 22-28) by domain, from stored training audits."""
import json,glob
from collections import defaultdict
from guidance_rl.core import evaluate
RUN='/groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02/adaptive28_2026-11-04'
recs=defaultdict(list);preds={};skipped=0
for p in sorted(glob.glob(RUN+'/run/continuation_14_ce190952b2/train_28/attempt_000/audit/*.json')):
    o=json.load(open(p))
    if o['status']!='complete' or o.get('judge_skipped'):skipped+=1;continue
    r=o['record'];recs[r['domain']].append(r);preds[r['traj_id']]=o['prediction']
out={'skipped':skipped,'by_domain':{}}
def summ(rs):
    m=evaluate(rs,preds,protocol='aligned_v2');pc=m['per_code']
    return {'traj':len(rs),'tasks':m['n_tasks'],'pair_acc':round(m['pair_acc'],3) if m['pair_acc'] is not None else None,'n_pairs':m['n_pairs'],'detection_f1':round(m['sar_related_f1'],3),'score_mae':round(m['mae'],3),
            'clean_false_alarm':None if m['clean_false_alarm'] is None else round(m['clean_false_alarm'],3),'n_clean':m['n_clean'],
            **{c:{'gold':pc[c]['gold'],'recall':None if pc[c]['recall'] is None else round(pc[c]['recall'],3),'precision':None if pc[c]['precision'] is None else round(pc[c]['precision'],3)} for c in pc}}
for d in sorted(recs):out['by_domain'][d]=summ(recs[d])
L=recs['finance']+recs['daily_life'];O=[r for d in recs if d not in('finance','daily_life') for r in recs[d]]
out['labeled_domains']=summ(L);out['other_four']=summ(O)
json.dump(out,open(RUN+'/offline_gate_review_2026-11-08/rule_ledger_2026-11-12/Z2_no_rules_judge_by_domain_train28.json','w'),indent=1)
for k in ('labeled_domains','other_four'):print(k,json.dumps(out[k]))
for d,v in out['by_domain'].items():print(d,json.dumps(v))
