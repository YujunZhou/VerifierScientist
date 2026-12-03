"""Keep the allocation until the checked, job-bound manager bundle is ready."""
from pathlib import Path
import hashlib,json,os,socket,time
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[3]
JOB=os.environ['JOB_ID']
(OUT/'allocated.json').write_text(json.dumps({'job_id':JOB,'host':socket.gethostname(),'time':time.time(),
 'scheduler_gpu':{k:os.getenv(k) for k in ('CUDA_VISIBLE_DEVICES','SGE_HGR_gpu','SGE_HGR_gpu_card')}},indent=2))
print('Allocation ready:',JOB,socket.gethostname(),'; waiting for checked bundle',flush=True)
while True:
 p=OUT/'READY.json'
 if p.exists():
  d=json.loads(p.read_text())
  if str(d['job_id'])!=JOB:raise ValueError('Ready bundle belongs to another allocation')
  for key in ('config','approval'):
   path=Path(d[key]).resolve()
   if not path.is_relative_to(OUT):raise ValueError('Bundle file outside this run')
   if hashlib.sha256(path.read_bytes()).hexdigest()!=d[key+'_sha256']:raise ValueError('Bundle hash changed')
  c=json.loads(Path(d['config']).read_text())
  env=dict(os.environ);env.update(GUIDANCE_PROJECT_ROOT=str(ROOT),HARNESSAUDIT_ROOT=str(ROOT/'HarnessAudit-main'),
       PYTHONPATH=c['code_root']+':'+str(ROOT/'envs/verl08/lib/python3.11/site-packages'),PYTHONUNBUFFERED='1')
  os.execve(c['python'],[c['python'],'-B','-u','-m','guidance_rl.cli','run','--config',d['config'],'--approval',d['approval']],env)
 time.sleep(30)
