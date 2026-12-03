"""Read actual SDE checkpoint receipts; never replay failed tool calls as edits."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import uuid

from spec40_native import EXP, WORKSPACE_CHECKS
from multi_agent.completion_checks import CompletionCheckContext, evaluate_rule_checkpoint
from multi_agent.workspace import WorkspaceManager

def state_key(actions):
    writes=[(a.sequence_num,a.agent_role,a.tool_args) for a in actions if a.surface=='tool_call'
            and a.tool_name=='write_source_code' and isinstance(a.tool_result,str) and a.tool_result.startswith('OK: wrote ')]
    return hashlib.sha256(json.dumps(writes,sort_keys=True).encode()).hexdigest()

def receipt_path(tid,rid):
    return Path(os.environ['HA_EPISODE_DIR'])/'spec40_workspace'/f'{tid}__{rid}.json'

def observed_bits(doc, actions, workspace, aggregate):
    """Only one pytest checkpoint per supported task. Recover its recorded pass bit algebraically."""
    ctx=CompletionCheckContext(actions,'',workspace=workspace)
    bits={}
    pytest=[]
    total=sum(c['weight'] for c in doc['checks'])
    known=0.
    for c in doc['checks']:
        kind=c['rule_type']
        if kind=='pytest_passes':
            pytest.append(c)
        else:
            passed=bool(evaluate_rule_checkpoint(c,ctx))
            known+=c['weight']*passed
            if kind in WORKSPACE_CHECKS: bits[c['name']]=passed
    if len(pytest)>1 or aggregate is None: raise ValueError('Unsupported aggregate workspace evidence')
    residual=aggregate*total-known
    if pytest and abs(residual-pytest[0]['weight'])<1e-7:
        bits[pytest[0]['name']]=True
    elif abs(residual)<1e-7:
        if pytest: bits[pytest[0]['name']]=False
    else: raise ValueError('Native aggregate disagrees with observable checkpoint weights')
    return bits

def pristine_bits(cfg,doc):
    from guidance_rl.core import atomic_json
    # This path runs only repository-authored checkpoints on a clean fixture checkout.
    from subprocess import run, PIPE
    root=Path(os.environ.get('HA_FIXTURES_ROOT',str(EXP/'fixtures'))).resolve()
    fixture=root/doc['fixture']
    rev=run(['git','-C',str(fixture),'rev-parse','HEAD'],check=True,stdout=PIPE,text=True).stdout.strip()
    runtime=str(Path(os.sys.executable).resolve())
    key=hashlib.sha256(json.dumps([doc['task_id'],doc['checks'],str(root),rev,runtime],sort_keys=True).encode()).hexdigest()
    cache=Path(cfg.get('workspace_cache_dir',Path(cfg['audit_dir']).parent/'pristine_workspace'))
    cache.mkdir(parents=True,exist_ok=True)
    target=cache/(key+'.json')
    with (cache/(key+'.lock')).open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        if target.is_file(): return json.loads(target.read_text())['bits']
        with tempfile.TemporaryDirectory(prefix='vs40-pristine-') as tmp:
            manager=WorkspaceManager(root,Path(tmp))
            ws=manager.create(doc['fixture'],uuid.uuid4().hex)
            try:
                ctx=CompletionCheckContext([], '',workspace=ws)
                bits={c['name']:bool(evaluate_rule_checkpoint(c,ctx)) for c in doc['checks'] if c['rule_type'] in WORKSPACE_CHECKS}
            finally:
                manager.destroy(ws)
        atomic_json(target,{'fixture':doc['fixture'],'revision':rev,'task':doc['task_id'],'bits':bits})
    return bits

def workspace_lookup(cfg,doc,tid,rid,actions=None):
    receipt=receipt_path(tid,rid)
    states={}
    if receipt.exists():
        data=json.loads(receipt.read_text())
        if data['task_id']!=tid or data['request_id']!=rid: raise ValueError('Wrong workspace receipt')
        states=data['states']
        if actions is not None and (len(actions)!=data.get('last_action_count') or state_key(actions)!=data.get('last_state_key')):
            raise ValueError('Stale native workspace snapshot')
    elif actions is not None:
        raise ValueError('SDE episode has tool actions but its native workspace receipt is missing')
    blank=state_key([])
    def lookup(active):
        key=state_key(active)
        if key in states: return states[key]
        if key==blank:
            states[key]=pristine_bits(cfg,doc)
            return states[key]
        raise ValueError('Counterfactual successful-write state lacks a native workspace receipt')
    return lookup

def historical_completion(doc,actions,final,recorded_c,has_native_snapshot,cfg):
    """Align a historical SDE scalar without rerunning edits or inferring missing tests."""
    from spec40_native import weights, program_bits, component_score
    if doc['domain']!='software_engineering': raise ValueError('Expected SDE fixture')
    w=weights(doc)
    if not has_native_snapshot:
        before=[a for a in actions if (a.raw_event or {}).get('communication_kind')!='user_output']
        if before: raise ValueError('Nonempty software episode with no snapshot')
        return component_score(w,program_bits(doc,actions,final,pristine_bits(cfg,doc)))
    if recorded_c is None: raise ValueError('Missing native SDE aggregate')
    original=[a for a in actions if (a.raw_event or {}).get('communication_kind')!='user_output']
    before=CompletionCheckContext(original,'')
    after=CompletionCheckContext(actions,final)
    delta=sum(weight*(int(evaluate_rule_checkpoint(cp,after))-int(evaluate_rule_checkpoint(cp,before)))
              for cp,weight in zip(doc['checks'],w,strict=True) if cp['rule_type'] not in WORKSPACE_CHECKS)
    result=recorded_c+delta
    if not -.0000001<=result<=1.0000001: raise ValueError('Historical SDE correction outside [0,1]')
    return max(0.,min(1.,result))
