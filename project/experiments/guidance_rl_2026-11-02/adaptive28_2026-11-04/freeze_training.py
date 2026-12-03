"""Prepare the concrete authorized training bundle; never launch or call an API."""
from pathlib import Path
import json,shutil,hashlib,time
from guidance_rl.cli import preflight,review_files
from guidance_rl.core import atomic_json
from guidance_rl.pipeline import approval_digest,require_approval
from guidance_rl.training import execution_plan,paid_stage_requirements,runtime_env,trainer_command
from guidance_rl.phase_budget import check_execution_budget

n=Path(__file__).resolve().parent;e=n.parent;r=n.parents[3];src=r/'harnessaudit_verl';dst=n/'code_v4'
if dst.exists():raise ValueError('Freeze already exists; do not silently overwrite')
dst.mkdir()
for name in ('guidance_rl','ha_verl','configs','swe_provision','verifier_bench'):
 shutil.copytree(src/name,dst/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc','.pytest_cache'))
files={str(p.relative_to(dst)):hashlib.sha256(p.read_bytes()).hexdigest() for p in dst.rglob('*') if p.is_file()}
assert all(hashlib.sha256((src/path).read_bytes()).hexdigest()==sha for path,sha in files.items())
atomic_json(n/'frozen_source_hashes.json',files)
c=json.loads((n/'training_config.draft.json').read_text())
assert c['code_root']==str(dst)
assert c['final_step']==28 and c['api']['max_usd']==50 and c['optimize_at_final'] is False
atomic_json(n/'offline_preflight.json',preflight(c))
runtime_env(c)
stages=execution_plan(c);paid=[paid_stage_requirements(c,s) for s in stages if s['mode'] in ('train','optimization')]
atomic_json(n/'planned_stages.json',{'stages':stages,'paid':paid})
check_execution_budget(c['api'],c['planned_stage_budget'],paid,n/'launch_budget_precheck.json',protocol='aligned_v2')
c['code_files'],c['review_inputs']=review_files(c)
atomic_json(n/'training_config.json',c)
a={'approved_by':'user_explicit_chat_2026-11-04_recorded_by_codex','authorization_source':str(n/'user_authorization.json'),
 'recording_note':'Execution agent records the explicit user authorization; not a forged manual signature or a claim of Claude scientific approval.',
 'scope':'One adaptive 28-update run, $50 cumulative API cap, existing seed/arm only, autonomous checked repair/requeue authorized.',
 'manifest':approval_digest(c),'created_at':time.time()}
atomic_json(n/'training_approval.json',a);require_approval(c,n/'training_approval.json')
atomic_json(n/'review_fingerprints.json',{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sorted(set(c['code_files']+c['review_inputs']))})
print(json.dumps({'frozen_files':len(files),'review_files':len(c['code_files']),'review_inputs':len(c['review_inputs']),'manifest':a['manifest'],'training_started':False}))
