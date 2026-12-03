from __future__ import annotations
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

ENGINE=Path(__file__).resolve().parent
SPEC=ENGINE.parent
EXP=SPEC.parent
OLD=EXP/'adaptive28_2026-11-04'
CONFIG=json.loads((OLD/'training_config_v5.json').read_text())
sys.path.insert(0,CONFIG['code_root'])
from guidance_rl.training import trainer_command, validate_checkpoint

ARMS={'main':'main','fixed':'frozen_table','subtractive':'subtract','daily':'daily_redline','replay':'replay'}
PREP=Path(CONFIG['prepared'])
WORKER=SPEC/'reward/worker.py'
VALID=SPEC/'eval/validation.parquet'
START_TABLE=SPEC/'tables/snapshot_000.json'

def prepare_tool_overlay():
    import yaml
    p=Path(CONFIG['tool_config'])
    old=p.read_text()
    key='class_name: ha_verl.tool_v09.HarnessAuditToolV09'
    n=len(yaml.safe_load(old)['tools'])
    if old.count(key)!=n:raise ValueError('unexpected passthrough classes in original tool catalog')
    new=old.replace(key,'class_name: spec40_tool.Spec40Tool')
    dest=ENGINE/'tools.yaml'
    if dest.exists() and dest.read_text()!=new:raise ValueError('tool overlay differs from original catalog')
    if not dest.exists():
        with tempfile.NamedTemporaryFile(mode='w',dir=dest.parent,delete=False) as f:
            f.write(new); tmp=f.name
        os.replace(tmp,dest)
    return dest


def read(path):
    return json.loads(Path(path).read_text())

def publish(path,body):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,delete=False) as f:
        json.dump(body,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno());name=f.name
    os.replace(name,path)

def hashfile(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def setopts(args,values):
    cmd=list(args);remaining=dict(values)
    for i,arg in enumerate(cmd):
        name=arg.partition('=')[0]
        if name in remaining:cmd[i]=name+'='+str(remaining.pop(name))
    cmd.extend(k+'='+str(v) for k,v in remaining.items())
    return cmd

def cmd_for(mode,target,attempt,resume):
    test=mode!='train'
    cmd=trainer_command(dict(CONFIG,run_dir=str(attempt)), 'test' if test else 'train', max(1,target),attempt,resume)
    cmd[:3]=[CONFIG['python'],'-B',str(ENGINE/'driver.py')]
    # Validation, shared initial test, and final test all use the same greedy n=1 settings.
    # The two additional development tasks must divide the SGLang agent-worker batch.
    # veRL rewards padded samples before discarding them; duplicate requests would pollute the audit.
    if mode=='validation':
        cmd=setopts(cmd,{'actor_rollout_ref.rollout.agent.num_workers':2,'data.val_batch_size':2})
    return setopts(cmd,{'actor_rollout_ref.rollout.multi_turn.tool_config_path':str(ENGINE/'tools.yaml'),
                       'data.val_files':str(PREP/'test_all.parquet' if mode=='test' else VALID),
                       'reward.custom_reward_function.path':str(WORKER),
                       '+ray_kwargs.ray_init.address':'local',
                       'trainer.experiment_name':'spec40_'+attempt.parent.parent.name+'_'+attempt.parent.name})

def manifest_for(cp):
    validate_checkpoint(cp)
    parts=['data.pt']+[f'actor/{k}_world_size_3_rank_{r}.pt' for k in ('model','optim','extra_state') for r in range(3)]
    return {part:dict(bytes=(cp/part).stat().st_size,sha256=hashfile(cp/part)) for part in parts}

def rows(path):
    with path.open() as f:
        for line in f:
            if line.strip():yield json.loads(line)

def archived_order():
    # Only task IDs from November go into the protocol. No old model states, generations, or rewards.
    ledger={}
    for path in sorted((OLD/'run').glob('**/train_rollouts/*.jsonl')):
        step=int(path.stem)
        ids=[r['gts'] for r in rows(path)]
        if len(ids)!=192:continue
        if step in ledger and ledger[step]!=ids:raise ValueError(f'conflicting original order for step {step}')
        ledger[step]=ids
    assert set(ledger)==set(range(1,29))
    for batch in ledger.values():
        assert len(Counter(batch))==24 and set(Counter(batch).values())=={8}
    return ledger

def trace_key(r):
    halves=[r['vs40_key_hi'],r['vs40_key_lo']]
    if any(isinstance(x,bool) or not float(x).is_integer() or not 0<=x<2**24 for x in halves):
        raise ValueError('invalid paired trace identifier')
    return (int(halves[0])<<24)|int(halves[1])

def inspect_rows(path,step,expected,training=False):
    items=list(rows(path));ids=[x['gts'] for x in items]
    if Counter(ids)!=Counter(expected):
        raise ValueError(f'sample IDs/order mismatch at {path}')
    keys=[trace_key(r) for r in items]
    if len(set(keys))!=len(keys):raise ValueError(f'duplicate sampled trace in {path}')
    for r in items:
        v=r.get('score')
        if int(r['step'])!=step or not isinstance(v,(int,float)) or not math.isfinite(v) or not -1<=v<=1:
            raise ValueError(f'invalid reward/step in {path}')
    return items

def updates(path):
    result={}
    for row in rows(path):
        data=row['data'];step=row['step']
        if step in result:raise ValueError('duplicate optimizer metric')
        if not all(math.isfinite(data[k]) for k in ('actor/grad_norm','actor/lr','actor/pg_loss')):
            raise ValueError('nonfinite optimizer update')
        if data['actor/grad_norm']<0 or not math.isclose(data['actor/lr'],1.e-6,rel_tol=1e-6):
            raise ValueError('unexpected optimizer dynamics')
        result[step]=data['actor/grad_norm']
    return result
