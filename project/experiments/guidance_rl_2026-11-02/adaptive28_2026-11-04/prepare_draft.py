from pathlib import Path
import json,hashlib,math
n=Path(__file__).resolve().parent;e=n.parent
files=sorted((e/'third_review_fix_2026-11-03/E1/predictions').glob('*.json'));assert len(files)==720
rows=[]
for p in files:
 d=json.loads(p.read_text()); raw=Path(d['receipt']['path']).read_bytes(); assert hashlib.sha256(raw).hexdigest()==d['receipt']['sha256']; c=json.loads(raw)
 assert math.isclose(c['usd_upper'],d['stage_charged_usd'],rel_tol=0,abs_tol=1e-12); assert len(c['attempt_provenance'])==1
 rows.append({'prediction':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'receipt':d['receipt'],'usd':c['usd_upper'],'time':c['time']})
v=sorted(x['usd'] for x in rows);t=.95*(len(v)-1);lo=math.floor(t);p95=v[lo]+(v[lo+1]-v[lo])*(t-lo)
(n/'cost_evidence_E1_720.json').write_text(json.dumps(rows,indent=2)+'\n')
aud={'schema_version':1,'observed_at':max(x['time'] for x in rows),'sample_count':len(v),'unit_cost_p95':p95,'unit_cost_mean':sum(v)/len(v),'total_usd':sum(v),'models':['gpt-6-luna'],'score_protocol':'aligned_v2','provenance':{'source':'Complete independently reviewed E1: 720 fresh-trajectory judge calls, each one successful attempt','evidence_path':str(n/'cost_evidence_E1_720.json'),'evidence_sha256':hashlib.sha256((n/'cost_evidence_E1_720.json').read_bytes()).hexdigest(),'review':str(e/'audit/claude_full_eval_quality_review_2026-11-03.md'),'limitations':'Training distributions change. Same-model generator costs are estimated using judge calls; p95 is not a bound. Shared $50 ledger is the hard cap. Explicit 120h cost validity covers this 72h allocation; observation time is not refreshed.'}}
(n/'cost_audit_E1_720.json').write_text(json.dumps(aud,indent=2)+'\n')
c=json.loads((e/'review_followup_2026-11-03/training_launch_v1.json').read_text()); c.pop('code_files',None);c.pop('review_inputs',None)
c.update(code_root=str(n/'code_v4'),run_dir=str(n/'run'),final_step=28,optimize_at_final=False)
c['api'].update(max_usd=50,max_transport_retries=0)
c['optimization']['stage']='adaptive28-2026-11-04';c['optimization']['semantic_auditor_model']='gpt-6-luna'
c['planned_stage_budget']={'cost_audit':str(n/'cost_audit_E1_720.json'),'cost_audit_sha256':hashlib.sha256((n/'cost_audit_E1_720.json').read_bytes()).hexdigest(),'max_cost_age_hours':120,'min_cost_samples':720,'stages':{name:{'planned_calls':num,'margin_usd':.10,'reserve_after_usd':0} for name,num in [('train_01_smoke',192),('train_07',1152),('optimization_07',2642),('train_14',1344),('optimization_14',2642),('train_21',1344),('optimization_21',2642),('train_28',1344)]}}
(n/'training_config.draft.json').write_text(json.dumps(c,indent=2)+'\n')
print(json.dumps({'sample_count':720,'sum':sum(v),'mean':sum(v)/len(v),'p95':p95,'observed_at':aud['observed_at'],'projected_remaining':13302*p95+.8},indent=2))
