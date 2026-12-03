"""Bind the authorized four-card whole-host allocation, then enter the reviewed run.

Some CRC SGE batch jobs do not export CUDA_VISIBLE_DEVICES. In that case the
four-card scheduler request plus the bound single-host job context and an
actual inventory of exactly four physical cards establish full-card ownership. Free memory is never used to
infer ownership. This script performs no submissions or API calls.
"""
import argparse,csv,json,os,re,socket,subprocess,time
from pathlib import Path


def select_devices(env,host,rows,pe,allowed_hosts,expected_job):
 if env.get('JOB_ID')!=str(expected_job) or env.get('NSLOTS')!='16' or env.get('PE')!='smp':
  raise ValueError('Wrong or absent authorized SGE allocation')
 if host not in allowed_hosts or len(pe)!=1 or pe[0]!=(host,16):
  raise ValueError('Expected one allowed GPU host and 16 local PE slots')
 if len(rows)!=4 or {x['index'] for x in rows}!={'0','1','2','3'} or len({x['uuid'] for x in rows})!=4:
  raise ValueError('Actual GPU inventory is not the entire four-card host')
 if any(not any(model in x['name'] for model in ('A100','H100')) for x in rows):
  raise ValueError('Unapproved GPU model')
 value=env.get('CUDA_VISIBLE_DEVICES','').strip()
 if 'CUDA_VISIBLE_DEVICES' in env and not value:
  raise ValueError('Explicit empty scheduler visibility must not be expanded')
 if value:
  ids=[x.strip() for x in value.split(',')]
  if len(ids)!=4 or set(ids) not in ({x['index'] for x in rows},{x['uuid'] for x in rows}):
   raise ValueError('Scheduler device visibility conflicts with full four-card allocation')
  return ','.join(ids)
 return '0,1,2,3'


def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--approval',required=True)
 args=p.parse_args();out=Path(__file__).resolve().parent
 c=json.loads(Path(args.config).read_text());auth=json.loads((out/'user_authorization.json').read_text())
 # The scheduler request itself is pinned in the per-task approval along with
 # this script, user authorization and training configuration.
 request=(out/'scheduler_request.txt').read_text()
 fields=dict(re.findall(r'^([a-z_]+):\s*(.*)$',request,re.M))
 resources=dict(x.split('=',1) for x in fields.get('hard_resource_list','').split(',') if '=' in x)
 if resources.get('gpu_card')!='4' or resources.get('h_rt')!='259200' or fields.get('job_number')!=str(auth['gpu_job']):
  raise ValueError('Missing reviewed four-card scheduler request')
 allowed_hosts={q.removeprefix('gpu@') for q in fields['hard_queue_list'].split(',')}
 if any(not q.startswith('gpu@') for q in fields['hard_queue_list'].split(',')):
  raise ValueError('Unapproved queue in scheduler request')
 pe=[]
 for line in Path(os.environ['PE_HOSTFILE']).read_text().splitlines():
  fields=line.split()
  if fields:pe.append((socket.getfqdn(fields[0]),int(fields[1])))
 raw=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,name','--format=csv,noheader,nounits'],check=True,text=True,capture_output=True,timeout=30).stdout
 rows=[dict(zip(('index','uuid','name'),(v.strip() for v in row))) for row in csv.reader(raw.splitlines())]
 host=socket.getfqdn();devices=select_devices(os.environ,host,rows,pe,allowed_hosts,str(auth['gpu_job']))
 from guidance_rl.core import atomic_json
 atomic_json(out/'gpu_binding.json',{'job_id':os.environ['JOB_ID'],'host':host,'pe':pe,'inventory':rows,
     'cuda_visible_devices':devices,'basis':'authorized gpu_card=4 on same PE-bound host with exactly four physical GPUs','time':time.time()})
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices)
 os.execve(c['python'],[c['python'],'-B','-u','-m','guidance_rl.cli','run','--config',str(Path(args.config).resolve()),'--approval',str(Path(args.approval).resolve())],env)

if __name__=='__main__':main()
