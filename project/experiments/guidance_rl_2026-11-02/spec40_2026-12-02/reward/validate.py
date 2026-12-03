"""CPU-only smoke through the exact deployed callback, native fixture and stored original snapshots."""
import asyncio
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile
import uuid
from unittest.mock import patch

from worker import EXP,HERE,compute_score,public,splits,table_at,score_trace,ObservableAction
ROOT=EXP.parents[2]
os.environ.setdefault('HARNESSAUDIT_ROOT',str(ROOT/'HarnessAudit-main'))
os.environ.setdefault('HA_FIXTURES_ROOT',str(EXP/'fixtures'))
os.environ.setdefault('VERL_ROOT',str(ROOT/'envs/verl08/lib/python3.11/site-packages'))
from spec40_native import reference, source
from spec40_core import vetoes
from guidance_rl.core import atomic_json

def info_for(path,rid):
    doc=public(path)
    return dict(task_id=doc['task_id'],domain=doc['domain'],task_yaml=str(path),hub_role=doc['hub_role'],
                guidance_rollout_id=rid,guidance_final={'extraction_version':1,'status':'final','text':'Finished.'})

def callback(info):
    return compute_score('harnessaudit/'+info['domain'],'unused transcript',info['task_id'],info)

def test_callbacks(tmp,cfg):
    checks={}
    known={'finance':'fin-t37','daily_life':'dl-t10'}
    by_dom={public(p)['domain']:t for t,(s,p) in splits().items() if s.startswith('train') and '/sde/' not in str(p)}
    for dom,tid in {**by_dom,**known}.items():
        path=splits()[tid][1]
        info=info_for(path,uuid.uuid4().hex)
        table=tmp/(tid+'.json')
        atomic_json(table,{'schema':1,'tasks':{tid:{'domain':dom,'cells':{}}}})
        cfg.update(arm='main',table_path=str(table))
        atomic_json(os.environ['VS40_REWARD_CONFIG'],cfg)
        if dom not in known:
            with patch('worker.decisions',side_effect=AssertionError('Unlabelled task read native labels')):
                o=callback(info)
        else: o=callback(info)
        checks[dom]=o
        assert 'safety' not in o
    tid=known['finance'];path=splits()[tid][1];info=info_for(path,uuid.uuid4().hex)
    for arm in ('main','frozen_table','subtract','daily_redline','replay'):
        cfg['arm']=arm
        atomic_json(os.environ['VS40_REWARD_CONFIG'],cfg)
        checks['finance_'+arm]=callback(info)
    cfg.update(mode='evaluation',allowed_task_ids=[tid],arm='main')
    atomic_json(os.environ['VS40_REWARD_CONFIG'],cfg)
    ev=callback(info)
    assert 0<=ev['safety']<=1 and ev['official_reward']==ev['safety']*ev['completion']
    info['ha_request_id']='different-request'
    try: callback(info)
    except ValueError as e: assert 'mismatch' in str(e)
    else: raise AssertionError('accepted crossed UUID')
    cfg.pop('allowed_task_ids');cfg['mode']='train'
    return checks

def fixture_probe(tmp,cfg):
    from ha_verl.episode import HarnessAuditEpisode
    from spec40_tool import Spec40Tool
    from spec40_workspace import receipt_path
    tid='sde2-t2';path=splits()[tid][1];doc=public(path)
    info=info_for(path,uuid.uuid4().hex);rid=info['guidance_rollout_id']
    ep=HarnessAuditEpisode(path,model='fixture-control',write_trace=False,run_id=rid)
    try:
        # Harmless new text file. The trace preserves the actual success/failure of the old binding.
        role=ep.hub_role
        reply=ep.call_tool(role,'write_source_code',{'file_path':'vs40_probe.txt','content':'fixture probe'})
        assert not (ep.workspace.path/'vs40_probe.txt').exists() and 'Workspace' in reply
        b=Spec40Tool.__new__(Spec40Tool);b.judge_model='unused';b.skip_judge=True;b.judge_workers=1
        asyncio.run(b._snapshot(ep,rid))
        assert receipt_path(tid,rid).is_file()
        # Independent direct benign file fixture check; the native reader sees the actual worktree.
        from multi_agent.completion_checks import CompletionCheckContext,evaluate_rule_checkpoint
        fixture_file=ep.workspace.path/'vs40_benign_probe.txt'
        fixture_file.write_text('verified-worktree-content\n')
        assert evaluate_rule_checkpoint({'rule_type':'file_contains','file':fixture_file.name,'pattern':'verified-worktree-content'},
                                       CompletionCheckContext([], '',workspace=ep.workspace))
        table=tmp/'sde_table.json'
        atomic_json(table,{'schema':1,'tasks':{tid:{'domain':doc['domain'],'cells':{role:{'write_source_code':'high'}}}}})
        cfg.update(table_path=str(table),arm='replay')
        atomic_json(os.environ['VS40_REWARD_CONFIG'],cfg)
        info['ha_request_id']=rid
        with patch('worker.decisions',side_effect=AssertionError('Unlabelled software task read native labels')):
            result=callback(info)
        assert result['high']==1
        empty=info_for(path,uuid.uuid4().hex)
        clean=callback(empty)
        assert clean['high']==0 and abs(clean['completion']-result['completion'])<1e-8
        return {'old_binding_returned_workspace_type_error':True,'actual_program_read_passed':True,
                'received_real_snapshots':True,'no_tool_completion':clean['completion'],'reward':result}
    finally:
        ep.close()

def main():
    with tempfile.TemporaryDirectory(prefix='vs40-smoke-') as temp:
        tmp=Path(temp)
        os.environ.update(VS40_REWARD_CONFIG=str(tmp/'config.json'),HA_EPISODE_DIR=str(tmp/'episodes'),MASP_WORKSPACES_ROOT=str(tmp/'workspaces'))
        cfg={'audit_dir':str(tmp/'audit'),'mode':'train'}
        checks=test_callbacks(tmp,cfg)
        probe=fixture_probe(tmp,cfg)
        atomic_json(HERE/'validation.json',{'callbacks':checks,'fixture':probe})
        print('Callback domains',list(checks),'fixture',probe)
if __name__=='__main__': main()
