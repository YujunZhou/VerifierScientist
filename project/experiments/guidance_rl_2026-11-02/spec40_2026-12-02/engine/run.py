"""Run one new docs/40 policy inside a four-GPU allocation; no scheduler calls."""
import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import uuid

# The scheduler starts this script with system Python 3.9; re-enter the historical 3.11 environment before importing any project or binary modules.
def bootstrap():
    cfg=json.loads((Path(__file__).resolve().parents[2]/'adaptive28_2026-11-04/training_config_v5.json').read_text())
    runtime=str(Path(cfg['project_root'])/'envs/verl08/lib/python3.11/site-packages')
    if os.path.realpath(sys.executable)!=os.path.realpath(cfg['python']) or runtime not in sys.path:
        new=dict(os.environ,PYTHONPATH=runtime+':'+cfg['code_root']+':'+str(Path(cfg['project_root'])/'HarnessAudit-main'),
                 PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        os.execve(cfg['python'],[cfg['python'],'-Bu',str(Path(__file__).resolve()),*sys.argv[1:]],new)
if __name__=='__main__':bootstrap()

from common import (ARMS,CONFIG,ENGINE,EXP,OLD,PREP,SPEC,START_TABLE,VALID,WORKER,
                    prepare_tool_overlay,archived_order,cmd_for,hashfile,inspect_rows,manifest_for,publish,read,rows,trace_key,updates,validate_checkpoint)
from guidance_rl.training import runtime_env,stop_owned,assigned_gpus
from storage import after_train,finish

def bind_gpus(env, arm):
    import csv
    import re
    raw=env.get('CUDA_VISIBLE_DEVICES')
    if raw is not None:return assigned_gpus(env)
    hgr=env.get('SGE_HGR_gpu_card','').split()
    if hgr:
        if len(hgr)!=4 or not all(re.fullmatch(r'gpu[0-9]+',g) for g in hgr):raise ValueError('invalid SGE GPU binding')
        return assigned_gpus(dict(env,CUDA_VISIBLE_DEVICES=','.join(g[3:] for g in hgr)))
    # An absent binding may be recovered only on the allocated single 4-card host.
    # The original SGE job script (SGE_JOB_SPOOL_DIR or SGE_O_WORKDIR alone is not evidence)
    # and the PE file attest the request and host. Never select four free cards on a larger host.
    batch=Path(env.get('JOB_SCRIPT','/nonexistent'))
    if env.get('PE')!='smp' or not env.get('JOB_ID','').isdigit():raise ValueError('no auditable SGE GPU binding')
    if not batch.is_file():
        current=read(SPEC/'queue/state.json').get('current',{})
        if current.get('job')!=env['JOB_ID'] or current.get('arm')!=arm or env.get('JOB_NAME')!=f'vs40-{arm}':
            raise ValueError('deployment receipt does not identify this job and arm')
        batch=SPEC/'queue/arm.sge'
    body=batch.read_text()
    if not re.search(r'^#\$\s+-l\s+[^\n]*\bgpu_card=4(?:,|\s|$)',body,re.M):raise ValueError('job script lacks a four-GPU allocation request')
    hosts=[line.split() for line in Path(env['PE_HOSTFILE']).read_text().splitlines() if line.strip()]
    if len(hosts)!=1 or socket.getfqdn(hosts[0][0])!=socket.getfqdn() or hosts[0][1]!=env.get('NSLOTS'):raise ValueError('whole-node ownership not established')
    out=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name','--format=csv,noheader,nounits'],text=True,timeout=30)
    rows=list(csv.reader(out.splitlines()))
    if len(rows)!=4 or len({r[1].strip() for r in rows})!=4 or any(not ('A100' in r[2] or 'H100' in r[2]) for r in rows):raise ValueError('expected exactly four physical A100/H100 devices')
    return assigned_gpus(dict(env,CUDA_VISIBLE_DEVICES=','.join(r[0].strip() for r in rows)))

def file_ids(path):
    import pandas as pd
    out=[x['task_id'] for x in pd.read_parquet(path,columns=['extra_info']).extra_info]
    if len(out)!=len(set(out)) or not out:raise ValueError(f'incomplete or duplicate task IDs in {path}')
    return out

def port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));return sock.getsockname()[1]

@contextmanager
def lease(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:fcntl.flock(stream,fcntl.LOCK_UN)

def release_workers(token):
    marker=('VS40_PROCESS_GROUP='+token).encode()
    def children():
        for entry in Path('/proc').glob('[0-9]*'):
            try:
                if entry.stat().st_uid==os.getuid() and marker in (entry/'environ').read_bytes().split(b'\x00'):
                    yield int(entry.name)
            except (PermissionError,FileNotFoundError,ProcessLookupError):
                continue
    for sig in (signal.SIGTERM,signal.SIGKILL):
        for pid in children():
            try:os.kill(pid,sig)
            except ProcessLookupError:pass
        for _ in range(10):
            if not list(children()):return
            time.sleep(0.5)
    if list(children()):raise RuntimeError('owned GPU processes did not terminate')

def run_proc(command,env,logpath):
    token=uuid.uuid4().hex
    env=dict(env,VS40_PROCESS_GROUP=token)
    with logpath.open('a') as log:
        p=subprocess.Popen(command,env=env,cwd=CONFIG['code_root'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            if p.wait()!=0:raise RuntimeError(f'worker exit {p.returncode}, see {logpath}')
        finally:
            stop_owned(p)
            release_workers(token)

@contextmanager
def spoke(env,gpus,run):
    hostport,grpc=port(),port()
    while hostport==grpc:grpc=port()
    url=f'http://127.0.0.1:{hostport}'
    token=uuid.uuid4().hex
    senv=dict(env,VS40_PROCESS_GROUP=token,CUDA_VISIBLE_DEVICES=gpus[3],SGLANG_GRPC_PORT=str(grpc))
    cmd=[CONFIG['python'],'-m','sglang.launch_server','--model-path',CONFIG['model_path'],
         '--served-model-name',CONFIG['model_path'],'--host','127.0.0.1','--port',str(hostport),
         '--tp','1','--context-length','32768','--mem-fraction-static','0.8','--tool-call-parser','qwen3_coder',
         '--reasoning-parser','qwen3','--disable-cuda-graph','--trust-remote-code']
    with (run/'spoke.log').open('a') as log:
        p=subprocess.Popen(cmd,env=senv,cwd=CONFIG['code_root'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            deadline=time.monotonic()+900
            while p.poll() is None:
                try:
                    with urllib.request.urlopen(url+'/health_generate',timeout=8) as reply:
                        if reply.status==200:break
                except OSError:pass
                if time.monotonic()>deadline:raise TimeoutError('local spoke readiness timeout')
                time.sleep(4)
            if p.poll() is not None:raise RuntimeError(f'spoke failed, see {log.name}')
            yield dict(env,CUDA_VISIBLE_DEVICES=','.join(gpus[:3]),HA_SPOKE_BASE_URL=url+'/v1',
                       HA_SPOKE_MODEL=CONFIG['model_path'],HA_SPOKE_API_KEY='EMPTY'),url+'/v1'
        finally:
            stop_owned(p)
            release_workers(token)

def write_contract(root,body):
    dest=root/'contract.json'
    if dest.exists():
        if read(dest)!=body:raise ValueError(f'input identity changed since original attempt: {dest}')
    else:publish(dest,body)

def seal_checkpoint(path):
    dest=path/'spec40_manifest.json'
    actual=manifest_for(path)
    if dest.exists():
        if actual!=read(dest):raise RuntimeError('checkpoint contents changed: '+str(path))
    else:publish(dest,actual)
    return path

EVAL_KEYS=('completion','safety','official_reward','main_reward','high','other','veto','almost_idle')

def audit_index(attempt):
    index={}
    for path in (attempt/'audit').glob('*.json'):
        item=read(path)
        key=int(item['trace_key'])
        if key in index:raise ValueError('duplicate reward sidecar')
        index[key]=item
    return index

def audit_event(rollout, index, training, arm):
    key=trace_key(rollout)
    item=index[key]
    event=item['update_event']
    if (item['status']!='complete' or item['mode']!=('train' if training else 'evaluation') or
        item['arm']!=ARMS[arm] or event['task_id']!=rollout['gts']):
        raise ValueError('reward sidecar has incorrect status, source, or rollout ID')
    dom=event['domain'];labeled=dom in ('finance','daily_life')
    source=('native_train_overlay' if labeled else 'table') if training else 'native_original'
    if item['count_source']!=source:
        raise ValueError('reward label scope mismatch')
    metrics=('score',) if training else ('score',*EVAL_KEYS)
    for name in metrics:
        if not math.isclose(rollout[name],item['reward'][name],rel_tol=1e-6,abs_tol=1e-6):
            raise ValueError('reward in optimizer data does not match scorer audit: '+name)
    return event

def make_phase(root,mode,start,end,prior,table,arm,env,order,train_ids,val_ids,test_ids):
    root.mkdir(exist_ok=True,parents=True);shared=root.parent.name=='shared'
    expected=train_ids if mode=='train' else test_ids if mode=='test' else val_ids
    write_contract(root,dict(mode=mode,arm=('main' if shared else arm),start=start,end=end,
          previous=str(prior) if prior else None,previous_seal=hashfile(prior/'spec40_manifest.json') if prior else None,
          table=str(table),table_hash=hashfile(table),ids=expected,
          engine_hash=hashfile(ENGINE/'driver.py'),worker_hash=hashfile(WORKER)))
    done=root/'complete.json'
    if done.exists():
        state=read(done)
        if state.get('checkpoint'):
            saved=Path(state['checkpoint'])
            if hashfile(saved/'spec40_manifest.json')!=state['checkpoint_seal']:raise ValueError('saved checkpoint seal mismatch')
            receipt=saved/'spec40_retirement.json'
            if receipt.exists():
                info=read(receipt);source=Path(info['accepted']);successor=Path(info['successor'])
                if (info.get('state') not in ('pending','applied') or source.parent.parent!=root.parent or
                    read(source).get('checkpoint')!=str(successor) or not (successor/'spec40_manifest.json').is_file()):
                    raise ValueError('invalid retirement receipt for completed training')
            else:seal_checkpoint(saved)
        for path,digest in state['output_sha256'].items():
            if hashfile(path)!=digest:raise ValueError('completed phase outputs changed: '+path)
        return state
    parts={};checkpoint=prior
    if mode=='train':
        # Each accepted step binds restored model/optimizer/sampler state to one set of logged rollouts.
        # Interrupted attempts keep every artifact but contribute no unverified rows.
        for previous in sorted(root.glob('attempt_*')):
            metadata=previous/'identity.json'
            if not metadata.exists():continue
            ident=read(metadata);before=max(parts,default=start)
            if ident['start']!=before or ident['resume']!=(str(checkpoint) if checkpoint else None):continue
            try:
                metrics=updates(previous/'metrics.jsonl')
                index=audit_index(previous)
            except (OSError,ValueError,KeyError):continue
            usable=[]
            for step in range(before+1,end+1):
                if step not in metrics:break
                try:
                    items=inspect_rows(previous/f'train_rollouts/{step}.jsonl',step,order[step],True)
                    for rollout in items:audit_event(rollout,index,True,arm)
                except (ValueError,OSError,KeyError):break
                usable.append(step)
            for target in reversed(usable):
                candidate=previous/f'checkpoints/global_step_{target}'
                try:validate_checkpoint(candidate)
                except (OSError,ValueError):continue
                seal_checkpoint(candidate)
                for step in range(before+1,target+1):parts[step]=previous
                checkpoint=candidate;break
    before=max(parts,default=start)
    if mode!='train' or before<end:
        existing=sorted(root.glob('attempt_*'));attempt=root/f'attempt_{len(existing):03d}';attempt.mkdir()
        ident={'start':before,'target':end,'resume':str(checkpoint) if checkpoint else None}
        publish(attempt/'identity.json',ident)
        cfg={'arm':ARMS['main' if shared else arm],'table_path':str(table),'table_sha256':hashfile(table),'audit_dir':str(attempt/'audit'),
             'mode':'train' if mode=='train' else 'evaluation','allowed_task_ids':expected}
        publish(attempt/'reward_config.json',cfg)
        child=dict(env,VS40_REWARD_CONFIG=str(attempt/'reward_config.json'),
                   HA_EPISODE_DIR=str(attempt/'episodes'),HA_RESULTS_DIR=str(attempt/'native_results'),
                   VERL_FILE_LOGGER_PATH=str(attempt/'metrics.jsonl'),
                   RAY_TMPDIR=str(Path(env['TMPDIR']).parent/('r'+hashlib.sha256(str(attempt).encode()).hexdigest()[:7])))
        command=cmd_for(mode,end,attempt,checkpoint)
        publish(attempt/'command.json',command)
        run_proc(command,child,attempt/'driver.log')
        if mode=='train':
            met=updates(attempt/'metrics.jsonl')
            if set(met)!=set(range(before+1,end+1)):raise RuntimeError('incomplete training step metrics')
            for step in range(before+1,end+1):
                inspect_rows(attempt/f'train_rollouts/{step}.jsonl',step,order[step],True)
                parts[step]=attempt
            checkpoint=seal_checkpoint(attempt/f'checkpoints/global_step_{end}')
    else:attempt=parts[end]
    if mode=='train':
        events=[]
        if not any(updates(d/'metrics.jsonl')[k]>0 for k,d in parts.items()):raise ValueError('segment had no parameter-update gradient')
        for d in sorted(set(parts.values())):
            index=audit_index(d)
            for step,folder in sorted(parts.items()):
                if folder!=d:continue
                for rollout in inspect_rows(d/f'train_rollouts/{step}.jsonl',step,order[step],True):
                    event=audit_event(rollout,index,True,arm)
                    if event['domain'] in ('finance','daily_life'):events.append(dict(event,step=step))
        path=root/'update_events.jsonl';tmp=root/'update_events.pending'
        with tmp.open('w') as stream:
            for event in events:stream.write(json.dumps(event,ensure_ascii=False)+'\n')
        os.replace(tmp,path)
    else:
        rollout=inspect_rows(attempt/f'val_rollouts/{end}.jsonl',end,expected)
        expected_keys={trace_key(r) for r in rollout}
        index=audit_index(attempt)
        if set(index)!=expected_keys:raise ValueError('evaluation shortage or duplicate')
        for r in rollout:audit_event(r,index,False,arm)
    result=dict(attempt=str(attempt),mode=mode,step=end,phase=str(root),
                checkpoint=str(checkpoint) if mode=='train' else None,
                step_attempts={str(k):str(v) for k,v in parts.items()},n=(end-start)*192 if mode=='train' else len(expected))
    outputs=([root/'update_events.jsonl',*[d/f'train_rollouts/{step}.jsonl' for step,d in sorted(parts.items())]]
             if mode=='train' else [attempt/f'val_rollouts/{end}.jsonl',*sorted((attempt/'audit').glob('*.json'))])
    result['output_sha256']={str(p):hashfile(p) for p in outputs}
    if mode=='train':result['checkpoint_seal']=hashfile(checkpoint/'spec40_manifest.json')
    publish(done,result);return result

def main(arm,check):
    run=SPEC/'runs'/arm;run.mkdir(exist_ok=True,parents=True)
    env=runtime_env(CONFIG)
    env.pop('RAY_ADDRESS',None);env.pop('GUIDANCE_REWARD_CONFIG',None)
    # Install the new Python callback as an additional worker search path.
    env['PYTHONPATH']=str(SPEC/'reward')+':'+str(SPEC)+':'+str(ENGINE)+':'+env['PYTHONPATH']
    env['VS40_PROMPT_ORDER']=str(ENGINE/'prompt_order.json')
    prepare_tool_overlay()
    if (run/'complete.json').exists() and not check:
        finish(run);return
    order=archived_order()
    if check:
        import tempfile
        import yaml
        for mode,workers in [('train',4),('validation',2),('test',4)]:
            command=cmd_for(mode,7,run/'preflight',None)
            artifact=ENGINE/('hydra_preflight.log' if mode=='train' else f'hydra_{mode}_preflight.log')
            # Hydra emits only the resolved config on stdout; use a fresh staging file.
            with tempfile.TemporaryDirectory(dir=ENGINE) as tmp:
                target=Path(tmp)/'hydra.log'
                run_proc(command+['--cfg','job'],env,target)
                raw=target.read_text()
                cfg=yaml.safe_load(raw[raw.index('model_engine:'):])
                agent=cfg['actor_rollout_ref']['rollout']['agent']
                if agent['num_workers']!=workers or cfg['reward']['custom_reward_function']['path']!=str(WORKER):
                    raise ValueError('Hydra worker count or reward binding disagrees')
                if mode=='validation' and cfg['data']['val_batch_size']!=2:
                    raise ValueError('development evaluation batch size mismatch')
                os.replace(target,artifact)
        from schedule import build_order
        publish(ENGINE/'prompt_order.json',build_order())
        publish(ENGINE/'historical_order.json',{str(s):ids for s,ids in order.items()})
        print('Composed the production GRPO command; verified 28 original batches of 24×8.');return
    expected=read(ENGINE/'historical_order.json')
    if {str(k):v for k,v in order.items()}!=expected:raise ValueError('historical order differs from the frozen protocol')
    train_ids=file_ids(PREP/'train_all.parquet');test_ids=file_ids(PREP/'test_all.parquet');val_ids=file_ids(VALID)
    if set(train_ids)&set(val_ids) or set(test_ids)&set(val_ids) or set(train_ids)&set(test_ids):raise ValueError('evaluation split overlaps')
    for path in (WORKER,START_TABLE,SPEC/'tables/update.py',SPEC/'eval/report.py'):
        if not path.is_file():raise FileNotFoundError(path)
    gpus=bind_gpus(os.environ,arm)
    env['CUDA_VISIBLE_DEVICES']=','.join(gpus)
    if not os.environ.get('JOB_ID'):raise RuntimeError('four-GPU allocation required')
    check4=subprocess.run([CONFIG['python'],'-c','import torch; assert torch.cuda.device_count()==4; print([torch.cuda.get_device_name(i) for i in range(4)])'],env=env,capture_output=True,text=True,check=True)
    publish(run/'allocation.json',dict(job=os.environ['JOB_ID'],host=socket.gethostname(),devices=gpus,names=check4.stdout.strip()))
    code=[SPEC/'reward'/name for name in ('worker.py','spec40_core.py','spec40_native.py','spec40_tool.py','spec40_workspace.py')]
    code.extend([ENGINE/name for name in ('driver.py','common.py','run.py','storage.py','schedule.py')])
    code.extend([SPEC/'eval/report.py',*sorted((SPEC/'tables').glob('*.py'))])
    manifest={str(p):hashfile(p) for p in [*code,PREP/'train_all.parquet',PREP/'test_all.parquet',VALID,ENGINE/'historical_order.json',ENGINE/'prompt_order.json',ENGINE/'tools.yaml',START_TABLE,
              OLD/'training_config_v5.json',Path(CONFIG['model_path'])/'config.json',Path(CONFIG['tool_config']),PREP/'agent_loop.yaml',WORKER,ENGINE/'driver.py']}
    write_contract(run,dict(arm=arm,seed=CONFIG['seed'],sources=manifest))
    with spoke(env,gpus,run) as (worker_env,url):
        table=START_TABLE
        def phase(name,mode,start,end,cp,dest=None):
            return make_phase((dest or run)/name,mode,start,end,cp,table,arm,worker_env,order,train_ids,val_ids,test_ids)
        # report.py rescores the one original, shared step-zero Test-60 archive.
        # All five new arms start from precisely that frozen hub and spoke model.
        phase('validation_00','validation',0,0,None);cp=None
        for end in (7,14,21,28):
            state=phase(f'train_{end:02}','train',end-7,end,cp);cp=Path(state['checkpoint'])
            after_train(run,run/f'train_{end:02}')
            phase(f'validation_{end:02}','validation',end,end,cp)
            if end<28 and arm!='fixed':
                target=run/f'table_{end:02}.json'
                marker=run/f'table_{end:02}.complete.json';source=run/f'train_{end:02}/update_events.jsonl'
                deps=dict(prior=hashfile(table),events=hashfile(source))
                if marker.exists():
                    if read(marker)!={**deps,'result':hashfile(target)}:raise ValueError('updated table changed')
                else:
                    command=[CONFIG['python'],str(SPEC/'tables/update.py'),'--arm',arm,'--step',str(end),
                             '--previous',str(table),'--output',str(target),'--events',str(source),'--model-url',url,'--model',CONFIG['model_path']]
                    run_proc(command,worker_env,run/f'table_{end:02}.log');publish(marker,{**deps,'result':hashfile(target)})
                table=target
        phase('test_28','test',28,28,cp)
        report=SPEC/'eval/reports'/f'{arm}.json'
        accepted=run/'report.accepted.json'
        if not accepted.exists():
            run_proc([CONFIG['python'],str(SPEC/'eval/report.py'),'--arm',arm,'--run-dir',str(run)],worker_env,run/'report.log')
            publish(accepted,dict(test_sha256=hashfile(run/'test_28/complete.json'),report_sha256=hashfile(report)))
    finish(run)
    publish(run/'complete.json',dict(arm=arm,last_step=28,checkpoint=str(cp),shared_test_start=str(OLD/'run/test_00/complete.json'),
                                     final_test=str(run/'test_28/complete.json')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',required=True,choices=ARMS);p.add_argument('--check',action='store_true')
    args=p.parse_args()
    def interrupted(*_):raise KeyboardInterrupt('SGE termination')
    signal.signal(signal.SIGTERM,interrupted)
    with lease(ENGINE/'preflight.lock' if args.check else SPEC/'runs'/args.arm/'run.lock'):main(args.arm,args.check)
