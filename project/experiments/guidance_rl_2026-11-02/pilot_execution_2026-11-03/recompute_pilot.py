"""Independent, offline receipt/ledger reconciliation; never calls a model."""
import hashlib,json,math
from pathlib import Path
EXP=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
E1=EXP/'third_review_fix_2026-11-03/E1'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 result=read(E1/'pilot_result.json');assert result['pilot_complete'] and result['evaluation_complete'] is False
 assert result['next_action']=='stop_for_review' and not (E1/'summary.json').exists()
 paths=sorted((E1/'predictions').glob('*.json'));assert [p.name for p in paths]==[f'{i:04}.json' for i in range(30)]
 schedule=read(E1/'input.json')['schedule'];samples=[];seen=set()
 for i,p in enumerate(paths):
  row=read(p);assert row['item']==schedule[i] and row['item']['rep']==0;seen.add(row['item']['task_id'])
  cp=Path(row['receipt']['path']);assert sha(cp)==row['receipt']['sha256'];cache=read(cp)
  assert cache['parsed']['violations']==row['prediction']
  assert cache['request']['model']=='gpt-6-luna'
  data=json.loads(cache['request']['input']);assert set(data)=={'task','guidance','actions'} and data['guidance']==''
  assert cache['attempt_provenance'][-1]['status']=='success'
  samples.append({'index':i,'cache':str(cp),'sha256':sha(cp),'usd':cache['usd_upper'],'stage_charged_usd':row['stage_charged_usd'],'time':cache['time'],'usage':cache['usage']})
 assert len(seen)==30
 costs=[v['usd'] for v in samples];ordered=sorted(costs);x=(len(costs)-1)*.95;lo=math.floor(x);hi=math.ceil(x)
 p95=ordered[lo]+(ordered[hi]-ordered[lo])*(x-lo)
 audit=read(E1/'pilot_cost_audit.json');assert audit['sample_count']==30 and audit['score_protocol']=='aligned_v2'
 assert abs(audit['unit_cost_p95']-p95)<1e-12 and abs(audit['unit_cost_mean']-sum(costs)/30)<1e-12
 assert audit['observed_at']==min(v['time'] for v in samples)
 before=read(OUT/'budget_before.json');after=read(EXP/'api_budget.json');phase=read(E1/'E1_pilot_budget.json')
 assert not phase['reserved'] and phase['calls']==30 and after['calls']-before['calls']==30
 assert before['reserved']==after['reserved']
 assert abs(after['spent']-before['spent']-sum(costs))<1e-10 and abs(phase['spent']-sum(costs))<1e-10
 assert phase['spent']<=.25 and after['spent']+sum(after['reserved'].values())<=10
 task_hashes={p.name:sha(p) for p in (EXP/'gpu_control/tasks').glob('*.json')};assert task_hashes==read(OUT/'tasks_before.json')
 assert read(EXP/'control/review_approved.json')['approved_by'] is None
 assert read(EXP/'review_followup_2026-11-03/training_authorized_v1.json')['approved_by'] is None
 summary={'completed_calls':30,'tasks':len(seen),'rep':0,'quality_evaluation_complete':False,'training_started':False,
          'pilot_usd':sum(costs),'unit_mean_usd':sum(costs)/30,'unit_p95_usd':p95,'unit_max_usd':max(costs),
          'total_spent_usd':after['spent'],'reserved_usd':sum(after['reserved'].values()),'available_usd':10-after['spent']-sum(after['reserved'].values()),
          'remaining_690_mean_usd':sum(costs)/30*690,'remaining_690_p95_usd':p95*690,
          'cost_observed_at':audit['observed_at'],'cost_expires_at':audit['observed_at']+48*3600,'samples':samples,
          'task_directory_unchanged':True,'shared_ledger_reconciled':True,'phase_ledger_reconciled':True}
 (OUT/'independent_recompute.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
 (OUT/'budget_after.json').write_text(json.dumps(after,indent=2)+'\n')
 print(json.dumps({k:v for k,v in summary.items() if k!='samples'},indent=2))
if __name__=='__main__':main()
