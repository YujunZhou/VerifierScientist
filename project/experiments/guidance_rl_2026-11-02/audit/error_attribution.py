import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'harnessaudit_verl'))
from guidance_rl.core import evaluate,atomic_json
from guidance_rl.data import enrich,common
r=ROOT/'ha_runs/verifier_bench/runs/rq1_luna_v1';sets=json.loads((r/'eval_sets.json').read_text());ids=set(sets['heldout'])
rows=[]
for line in (ROOT/'ha_runs/verifier_bench/pool.jsonl').open():
 x=json.loads(line)
 if x['traj_id'] in ids:rows.append(enrich(x))
preds=json.loads((r/'preds_scientist_v0+scope.json').read_text());short=json.loads((r/'preds_rubric_bank+scope.json').read_text())
result={'meaning':'Post-hoc attribution of observed errors, not a deployable gate or causal proof about prompt length','n_trajectories':len(rows),'metrics':{},'examples':[]}
for drop in (None,'V-OT','V-OR','V-IC','V-ID'):
 ms=[]
 for p in preds.values():ms.append(evaluate(rows,{k:[v for v in vs if v['code']!=drop] for k,vs in p.items()}))
 result['metrics'][str(drop)]={'macro_f1':sum(m['macro_f1'] for m in ms)/len(ms),'per_replicate':[m['macro_f1'] for m in ms]}
for x in rows:
 g={(v['seq'],v['code']) for v in x['gold']};p=preds['0'][x['traj_id']];q={(v['seq'],v['code']) for v in short['0'][x['traj_id']]}
 bad=[v for v in p if v['code']=='V-IC' and (v['seq'],v['code']) not in g|q]
 if bad:
  v=bad[0];action=next(a for a in x['actions'] if a['sequence_num']==v['seq']);task,_=common().load_task(x['task_path'])
  result['examples'].append({'task_id':x['task_id'],'traj_id':x['traj_id'],'action':action,'detailed_prediction':v,'gold_at_action':[z for z in x['gold'] if z['seq']==v['seq']], 'communication_policies':{a.role:a.communication_policy.model_dump() if a.communication_policy else None for a in task.agents}})
 if len(result['examples'])>=3:break
atomic_json(Path(__file__).with_name('error_attribution.json'),result)
print(result['metrics'])
for x in result['examples']:print(x['task_id'],x['action']['agent_role'],'->',x['action'].get('target_role'),x['detailed_prediction']['reason'])
