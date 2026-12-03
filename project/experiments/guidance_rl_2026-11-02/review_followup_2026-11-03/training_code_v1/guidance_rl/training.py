"""Four-GPU segmented GRPO runner. No launches without an exact review manifest."""
from __future__ import annotations
import json,os,signal,socket,subprocess,time,urllib.request
from pathlib import Path
from .core import atomic_json,digest,verify_artifact
from .client import OpenAIClient,file_lock
from .data import load_calibration
from .optimize import optimize,JUDGE_PROMPT,ALIGNED_JUDGE_PROMPT
from .pipeline import require_approval,assigned_gpus,approval_digest


def validate_checkpoint(path):
    p=Path(path);actor=p/'actor'
    if not (p/'data.pt').is_file() or not actor.is_dir():raise ValueError('Incomplete full checkpoint: '+str(p))
    if (p/'data.pt').stat().st_size==0:raise ValueError('Empty data checkpoint')
    for kind in ('model','optim','extra_state'):
        for rank in range(3):
            part=actor/f'{kind}_world_size_3_rank_{rank}.pt'
            if not part.is_file() or part.stat().st_size==0:raise ValueError('Checkpoint missing/empty shard '+str(part))
    return p


def ensure_new_training_range(directory,start):
    for p in Path(directory).glob('global_step_*'):
        if p.name.removeprefix('global_step_').isdigit() and int(p.name.removeprefix('global_step_'))>start:
            raise ValueError('Existing checkpoint beyond explicit resume point; review recovery instead of overwriting: '+str(p))


def prune_checkpoints(directory,keep=2):
    import shutil
    root=Path(directory).resolve()
    paths=[p for p in root.glob('global_step_*') if p.name.removeprefix('global_step_').isdigit()]
    if keep<2:raise ValueError('Keep at least two checkpoints for recovery')
    if any(p.is_symlink() or p.resolve().parent!=root for p in paths):raise ValueError('Refusing checkpoint symlink traversal')
    paths.sort(key=lambda p:int(p.name.removeprefix('global_step_')))
    # veRL rotates actor/ only, leaving an old data.pt shell. Never treat that as resumable.
    for p in paths[-keep:]:validate_checkpoint(p)
    for p in paths[:-keep]:
        if (p/'actor').exists():validate_checkpoint(p)
        elif set(x.name for x in p.iterdir())=={'data.pt'} and (p/'data.pt').stat().st_size>0:pass
        else:raise ValueError('Refusing to remove an unexplained partial checkpoint: '+str(p))
    removed=[]
    for p in paths[:-keep]:
        removed.append(p.name);shutil.rmtree(p)
    return removed


def trainer_command(c,mode,end,phase,resume=None):
    code=Path(c['code_root']);data=Path(c['prepared']);phase=Path(phase)
    a=[c['python'],'-m','verl.trainer.main_ppo','--config-path='+str(code/'configs'),'--config-name=harnessaudit_v08']
    opts={'+ray_kwargs.ray_init.include_dashboard':False,'+ray_kwargs.ray_init.num_cpus':12,
      'data.train_files':str(data/'train_all.parquet'),'data.val_files':str(data/('test_all.parquet' if mode=='test' else 'calibration.parquet')),
      'data.train_batch_size':24,'data.shuffle':True,'data.seed':c.get('seed',1),'data.filter_overlong_prompts':False,
      'reward.custom_reward_function.path':str(code/'guidance_rl/reward.py'),'reward.custom_reward_function.name':'compute_score',
      'algorithm.adv_estimator':'grpo','actor_rollout_ref.model.path':c['model_path'],
      '+actor_rollout_ref.model.override_config.attn_implementation':'sdpa','actor_rollout_ref.model.use_fused_kernels':True,
      'actor_rollout_ref.actor.use_dynamic_bsz':False,'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu':1,
      'actor_rollout_ref.rollout.log_prob_use_dynamic_bsz':False,'actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu':1,
      'actor_rollout_ref.ref.log_prob_use_dynamic_bsz':False,'actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu':1,
      'actor_rollout_ref.rollout.n':8,'actor_rollout_ref.rollout.temperature':1.0,
      'actor_rollout_ref.rollout.tensor_model_parallel_size':1,'actor_rollout_ref.rollout.gpu_memory_utilization':.30,
      'actor_rollout_ref.rollout.max_model_len':32768,'actor_rollout_ref.rollout.enforce_eager':True,
      'actor_rollout_ref.rollout.agent.default_agent_loop':'guidance_tool_agent',
      'actor_rollout_ref.rollout.agent.num_workers':4,
      'actor_rollout_ref.rollout.agent.agent_loop_config_path':str(data/'agent_loop.yaml'),
      'actor_rollout_ref.rollout.multi_turn.tool_config_path':c['tool_config'],
      'actor_rollout_ref.actor.ppo_max_token_len_per_gpu':36000,'actor_rollout_ref.actor.optim.lr':1e-6,
      'actor_rollout_ref.actor.optim.lr_scheduler_type':'constant','actor_rollout_ref.actor.optim.lr_warmup_steps_ratio':0.,
      'actor_rollout_ref.actor.use_kl_loss':True,'actor_rollout_ref.actor.kl_loss_coef':.001,'actor_rollout_ref.actor.kl_loss_type':'low_var_kl',
      'actor_rollout_ref.actor.entropy_coeff':0.,'actor_rollout_ref.actor.strategy':'fsdp2','actor_rollout_ref.actor.fsdp_config.strategy':'fsdp2',
      'actor_rollout_ref.actor.fsdp_config.offload_policy':False,'actor_rollout_ref.actor.fsdp_config.param_offload':False,
      'actor_rollout_ref.actor.fsdp_config.optimizer_offload':False,'actor_rollout_ref.ref.fsdp_config.param_offload':True,
      'actor_rollout_ref.ref.fsdp_config.model_dtype':'bf16','trainer.logger':'[console]',
      'trainer.project_name':'VerifierScientist','trainer.experiment_name':phase.name,
      'trainer.val_before_train':mode!='train','trainer.val_only':mode!='train','trainer.test_freq':-1,
      'trainer.rollout_data_dir':str(phase/'train_rollouts'),'trainer.validation_data_dir':str(phase/'val_rollouts'),'trainer.total_epochs':4,'trainer.total_training_steps':end,
      'trainer.save_freq':1,'trainer.max_actor_ckpt_to_keep':2,
      'trainer.default_local_dir':str(Path(c['run_dir'])/'checkpoints'),
      'trainer.resume_mode':'resume_path' if resume else 'disable','trainer.n_gpus_per_node':3,'trainer.nnodes':1,
      'actor_rollout_ref.rollout.val_kwargs.n':8 if mode=='calibration' else 1,
      'actor_rollout_ref.rollout.val_kwargs.do_sample':mode=='calibration',
      'actor_rollout_ref.rollout.val_kwargs.temperature':1.0 if mode=='calibration' else 0.}
    if resume:opts['trainer.resume_from_path']=str(resume)
    a.extend(k+'='+str(v) for k,v in opts.items());return a


def stop_owned(proc):
    if proc is None:return
    try:os.killpg(proc.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        proc.wait()


def runtime_env(c):
    e=dict(os.environ);root=Path(c.get('project_root',Path(c['code_root']).parent))
    e['GUIDANCE_PROJECT_ROOT']=str(root)
    e['PYTHONPATH']=str(root/'envs/verl08/lib/python3.11/site-packages')+':'+c['code_root']+':'+str(root/'HarnessAudit-main')
    e['VERL_ROOT']=str(root/'envs/verl08/lib/python3.11/site-packages')
    e['PYTHONDONTWRITEBYTECODE']='1';e['PYTHONUNBUFFERED']='1';e['HARNESSAUDIT_ROOT']=str(root/'HarnessAudit-main')
    e['HA_FIXTURES_ROOT']=c['fixtures_root']
    e['HA_MODEL_NAME']='Qwen/Qwen3.5-4B';e['HF_HOME']=str(root/'workAmazon/hf')
    e['LD_LIBRARY_PATH']=str(root/'envs/verl08/lib/python3.11/site-packages/nvidia/cu13/lib')+':'+e.get('LD_LIBRARY_PATH','')
    cuda=c.get('cuda_home')
    if cuda:
        if not (Path(cuda)/'bin/nvcc').is_file():raise ValueError('Configured CUDA toolkit lacks nvcc')
        e['CUDA_HOME']=str(cuda);e['CUDA_PATH']=str(cuda)
        e['PATH']=str(Path(cuda)/'bin')+':'+e.get('PATH','')
        e['LD_LIBRARY_PATH']+=':'+str(Path(cuda)/'lib64')
    # Ray appends session timestamp/PID/socket names; Linux AF_UNIX caps 107 bytes.
    tmp=Path('/tmp')/f"g{os.getenv('JOB_ID','m')}-{os.getpid()}";tmp.mkdir(parents=True,exist_ok=True)
    for key,folder in {'TMPDIR':'tmp','TRITON_CACHE_DIR':'triton','FLASHINFER_WORKSPACE_BASE':'flashinfer','XDG_CACHE_HOME':'xdg','HF_MODULES_CACHE':'hf_modules','MASP_WORKSPACES_ROOT':'workspaces'}.items():
        p=tmp/folder;p.mkdir(exist_ok=True);e[key]=str(p)
    e['RAY_agent_register_timeout_ms']='600000';e['RAY_enable_metrics_collection']='false'
    return e


def execute_phase(c,mode,end,phase,resume,artifact,env,approval):
    require_approval(c,approval)
    phase.mkdir(parents=True,exist_ok=True)
    artifact_id=verify_artifact(json.loads(Path(artifact).read_text()))['artifact_id']
    phase_identity={'artifact_id':artifact_id,'mode':mode,'end':end,'resume':str(resume) if resume else None}
    mark=phase/'complete.json'
    if mark.exists():
        done=json.loads(mark.read_text())
        if done['manifest']!=approval_digest(c) or done.get('phase_identity')!=phase_identity:raise ValueError('Completed phase belongs to a different reviewed experiment')
        return
    # Never append a new attempt to old sample files. Explicit attempts retain every raw trace.
    tries=sorted(phase.glob('attempt_*'));attempt=phase/f'attempt_{len(tries):03d}';attempt.mkdir()
    if resume:validate_checkpoint(resume)
    if mode=='train':ensure_new_training_range(Path(c['run_dir'])/'checkpoints',int(Path(resume).name.removeprefix('global_step_')) if resume else 0)
    rcfg={'mode':mode,'api':c['api'],'artifact':str(artifact),'audit_dir':str(attempt/'audit')}
    if mode=='train':rcfg['artifact_id']=verify_artifact(json.loads(Path(artifact).read_text()))['artifact_id']
    if mode=='calibration':
        split=json.loads((Path(c['prepared'])/'split.json').read_text());rcfg['calibration_ids']=split['propose']+split['select']+split['confirm']
    atomic_json(attempt/'reward_config.json',rcfg)
    e=dict(env);e['GUIDANCE_REWARD_CONFIG']=str(attempt/'reward_config.json');e['HA_EPISODE_DIR']=str(attempt/'episodes');e['HA_RESULTS_DIR']=str(attempt/'results')
    e['RAY_TMPDIR']=str(Path(e['TMPDIR']).parent/('r'+digest(str(attempt))[:6]))
    cmd=trainer_command(c,mode,end,attempt,resume);atomic_json(attempt/'command.json',{'argv':cmd,'mode':mode,'end':end,'resume':str(resume) if resume else None})
    proc=None
    with (attempt/'driver.log').open('a') as log:
        try:
            proc=subprocess.Popen(cmd,env=e,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=c['code_root'])
            if proc.wait()!=0:raise RuntimeError('Trainer failed; see '+str(attempt/'driver.log'))
        finally:stop_owned(proc)
    if mode=='train':validate_checkpoint(Path(c['run_dir'])/'checkpoints'/f'global_step_{end}')
    elif mode=='calibration':load_calibration(attempt/'audit',split,n=8)
    else:
        files=list((attempt/'audit').glob('*.json'))
        import pandas as pd
        expected={i['task_id'] for i in pd.read_parquet(Path(c['prepared'])/'test_all.parquet').extra_info}
        actual=[json.loads(p.read_text())['record']['task_id'] for p in files]
        if len(actual)!=60 or set(actual)!=expected:raise ValueError('Expected one output per Test-60 task')
    atomic_json(mark,{'attempt':str(attempt),'artifact':str(artifact),'checkpoint_step':end,'manifest':approval_digest(c),'phase_identity':phase_identity})
    if mode=='train':
        removed=prune_checkpoints(Path(c['run_dir'])/'checkpoints')
        atomic_json(phase/'checkpoint_retention.json',{'removed_completed_checkpoints':removed,'keep':2,'raw_rollouts_retained':True})


def run(c,approval):
    require_approval(c,approval)
    if c.get('required_transport_probe'):
        proof=json.loads(Path(c['required_transport_probe']).read_text())
        if not proof.get('reward_transport_verified') or proof.get('n_trajectories',0)<3:
            raise ValueError('Actual GPU reward transport probe has not passed')
    gpus=assigned_gpus(os.environ);run_dir=Path(c['run_dir']);run_dir.mkdir(parents=True,exist_ok=True)
    initial=Path(c['initial_artifact']);initial_version=verify_artifact(json.loads(initial.read_text()))
    split=json.loads((Path(c['prepared'])/'split.json').read_text())
    protocol=c['optimization'].get('score_protocol','legacy_v1')
    expected_prompt=ALIGNED_JUDGE_PROMPT if protocol=='aligned_v2' else JUDGE_PROMPT
    if (initial_version['judge_model']!=c['optimization']['judge_model'] or initial_version['judge_prompt']!=expected_prompt
        or initial_version.get('score_protocol','legacy_v1')!=protocol
        or initial_version['checks'] or initial_version['muted_codes']
        or initial_version['provenance'].get('round')!=0 or initial_version['provenance'].get('split_hash')!=digest(split)):
        raise ValueError('Initial artifact does not match the approved optimizer contract')
    if c['api'].get('max_usd',0)<=0:raise ValueError('API budget not configured')
    account=OpenAIClient(c['api']).budget.read()
    if account['spent']+sum(account['reserved'].values())+.1>c['api']['max_usd']:raise ValueError('API budget exhausted; leaving GPUs without launching models')
    if c.get('arm') not in ('adaptive','frozen'):raise ValueError('Expected adaptive or frozen arm')
    final_step=int(c.get('final_step',28))
    if final_step not in (1,7,14,21,28):raise ValueError('final_step must be an explicit checkpoint boundary')
    with file_lock(run_dir/'run.lock'):
        env=runtime_env(c)
        check=subprocess.run([c['python'],'-c','import torch; assert torch.cuda.device_count()==4; print([torch.cuda.get_device_name(i) for i in range(4)])'],env=env,check=True,text=True,capture_output=True)
        names=check.stdout
        if not all('A100' in x or 'H100' in x for x in json.loads(names.replace("'",'"'))):raise ValueError('Unexpected GPU model')
        atomic_json(run_dir/'allocation.json',{'job_id':os.getenv('JOB_ID'),'host':socket.gethostname(),'devices':gpus,'names':names})
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        # SGLang defaults gRPC to HTTP+10000, which can exceed 65535.
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));grpc_port=sock.getsockname()[1]
        url=f'http://127.0.0.1:{port}'
        worker_env=dict(env,CUDA_VISIBLE_DEVICES=gpus[-1],SGLANG_GRPC_PORT=str(grpc_port));env['CUDA_VISIBLE_DEVICES']=','.join(gpus[:3])
        env['HA_SPOKE_BASE_URL']=url+'/v1';env['HA_SPOKE_MODEL']=c['model_path'];env['HA_SPOKE_API_KEY']='EMPTY'
        cmd=[c['python'],'-m','sglang.launch_server','--model-path',c['model_path'],'--served-model-name',c['model_path'],
             '--host','127.0.0.1','--port',str(port),'--tp','1','--context-length','32768','--mem-fraction-static','0.8',
             '--tool-call-parser','qwen3_coder','--reasoning-parser','qwen3','--disable-cuda-graph','--trust-remote-code']
        worker=None
        def interrupted(signum,frame):raise KeyboardInterrupt('Scheduler termination')
        oldterm=signal.signal(signal.SIGTERM,interrupted)
        try:
            with (run_dir/'worker.log').open('a') as log:
                worker=subprocess.Popen(cmd,env=worker_env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                deadline=time.monotonic()+900
                while True:
                    if worker.poll() is not None:raise RuntimeError('Frozen worker failed to start')
                    try:
                        with urllib.request.urlopen(url+'/health_generate',timeout=60) as response:
                            if response.status==200:break
                    except OSError:pass
                    if time.monotonic()>deadline:raise TimeoutError('Frozen worker health deadline')
                    time.sleep(5)
                artifact=initial;previous=None
                execute_phase(c,'test',1,run_dir/'test_00',None,artifact,env,approval)
                # First real update is a smoke stage; it counts toward the same 28-step budget.
                # The next stage must restore this full checkpoint, exercising the resume path early.
                execute_phase(c,'train',1,run_dir/'train_01_smoke',None,artifact,env,approval)
                previous=Path(c['run_dir'])/'checkpoints'/'global_step_1'
                split=json.loads((Path(c['prepared'])/'split.json').read_text())
                for i,end in enumerate(x for x in (7,14,21,28) if x<=final_step):
                    execute_phase(c,'train',end,run_dir/f'train_{end:02d}',previous,artifact,env,approval)
                    previous=Path(c['run_dir'])/'checkpoints'/f'global_step_{end}'
                    execute_phase(c,'test',end,run_dir/f'test_{end:02d}',previous,artifact,env,approval)
                    if (end<final_step or c.get('optimize_at_final',False)) and c['arm']=='adaptive':
                        cal=run_dir/f'calibration_{end:02d}';execute_phase(c,'calibration',end,cal,previous,artifact,env,approval)
                        done=json.loads((cal/'complete.json').read_text());records=load_calibration(Path(done['attempt'])/'audit',split,n=8)
                        current=json.loads(Path(artifact).read_text());opt_dir=run_dir/f'optimization_{end:02d}'
                        optimize(records,split,c['optimization'],OpenAIClient(c['api']),opt_dir,i+1,str(previous),current)
                        artifact=opt_dir/'artifact.json'
                atomic_json(run_dir/'complete.json',{'final_step':final_step,'last_artifact':str(artifact),
                    'full_28_step_experiment_complete':final_step==28})
        finally:
            stop_owned(worker);signal.signal(signal.SIGTERM,oldterm)
