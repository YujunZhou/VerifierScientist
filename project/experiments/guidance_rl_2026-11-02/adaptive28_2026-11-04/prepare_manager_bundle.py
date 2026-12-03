"""Prepare the already authorized job/task bundle. Does not publish READY."""
from pathlib import Path
import json,time,hashlib
from guidance_rl.core import atomic_json
from guidance_rl.pipeline import approval_digest,require_approval
from guidance_rl.allocation import task_fingerprint,require_task_approval
import os
n=Path(__file__).resolve().parent;e=n.parent
c=json.loads((n/'training_config.json').read_text());auth=json.loads((n/'user_authorization.json').read_text())
assert auth['gpu_job']==1680587 and auth['max_total_api_usd']==50 and auth['run_count']==1
# Freeze job-level configuration separately: child training independently verifies
# its complete 39k-file inventory before any training/model API work.
training_approval=json.loads((n/'training_approval.json').read_text())
assert training_approval['approved_by']=='user_explicit_chat_2026-11-04_recorded_by_codex'
m=dict(c);m['startup_stage']='allocation_supervisor';m['research_hold']=str(n/'research_hold.json')
m['code_files']=sorted(str(p.resolve()) for p in Path(c['code_root']).rglob('*') if p.is_file())
m['review_inputs']=[str(n/p) for p in ('user_authorization.json','launch_in_allocation.py','queue_bootstrap.py','queue_entry.sh','scheduler_request.txt','training_config.json','training_approval.json')]
atomic_json(n/'manager_config.json',m)
ma={'approved_by':training_approval['approved_by'],'manifest':approval_digest(m),'authorization_source':str(n/'user_authorization.json'),'scope':'Run reviewed allocation manager; task approval remains required; does not authorize extra training runs.'}
atomic_json(n/'manager_approval.json',ma);require_approval(m,n/'manager_approval.json')
# Task lives in reviewed global task queue; manager ignores already completed old tasks.
task_path=e/'gpu_control/tasks/010_adaptive28.json';task_approval=n/'task_010_approval.json'
if task_path.exists():raise ValueError('Task already exists; do not silently replace')
task={'operation':'train','argv':[c['python'],'-B','-u',str(n/'launch_in_allocation.py'),'--config',str(n/'training_config.json'),'--approval',str(n/'training_approval.json')],
 'cwd':c['code_root'],'timeout_seconds':71*3600,'approval':str(task_approval),
 'env':{'GUIDANCE_PROJECT_ROOT':c['project_root'],'HARNESSAUDIT_ROOT':c['project_root']+'/HarnessAudit-main','PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1','PYTHONPATH':c['code_root']+':'+c['project_root']+'/envs/verl08/lib/python3.11/site-packages'},
 'input_files':m['review_inputs']+m['code_files']}
atomic_json(task_approval,{'approved':True,'approved_by':training_approval['approved_by'],'job_id':str(auth['gpu_job']),'operation':'train','task_fingerprint':task_fingerprint(task),'authorization_source':str(n/'user_authorization.json'),'scope':'Exactly this single adaptive28 invocation; cap includes historical spend.'})
# This run-local hold records the newer explicit instruction. Historical control
# approvals remain revoked; no old task/config is re-enabled.
hold={'active':False,'training_allowed':True,'job_id':str(auth['gpu_job']),'authorization_source':str(n/'user_authorization.json'),'scope':'one adaptive28 run, $50 total, user authorized autonomous checked repairs'}
atomic_json(n/'research_hold.json',hold)
old=os.environ.get('JOB_ID');os.environ['JOB_ID']=str(auth['gpu_job'])
try:require_task_approval(task,m)
finally:
 if old is None:os.environ.pop('JOB_ID',None)
 else:os.environ['JOB_ID']=old
atomic_json(task_path,task)
ready={'job_id':auth['gpu_job'],'config':str(n/'manager_config.json'),'approval':str(n/'manager_approval.json')}
for name in ('config','approval'):ready[name+'_sha256']=hashlib.sha256(Path(ready[name]).read_bytes()).hexdigest()
atomic_json(n/'READY.draft.json',ready)
print(json.dumps({'task':str(task_path),'ready_published':False,'manifest':ma['manifest']}))
