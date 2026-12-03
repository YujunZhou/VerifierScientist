"""Trajectory-level reward; oracle labels are audit-only, never judge inputs."""
from __future__ import annotations
import json,os
from pathlib import Path
from guidance_rl.client import OpenAIClient
from guidance_rl.api_slots import bounded_api_slot
from guidance_rl.core import atomic_json,safety_score,verify_artifact,digest
from guidance_rl.data import common,enrich,append_final,load_exact_payload
from guidance_rl.optimize import judge_record


def build_record(task_id,info,final):
    from ha_verl.persist import rescore
    from ha_verl.reward import _tcr_det
    request=info.get('ha_request_id');rid=info['guidance_rollout_id']
    if request:
        payload=load_exact_payload(os.environ['HA_EPISODE_DIR'],task_id,str(request))
        if str(request)!=str(rid):raise ValueError('Tool request ID and rollout ID disagree')
    else:
        if not info.get('task_yaml') or not info.get('hub_role'):raise ValueError('No-tool trajectory lacks task metadata')
        payload={'task_id':task_id,'task_path':info['task_yaml'],'hub_role':info['hub_role'],'run_id':rid,'actions':[],
                 'domain':info.get('domain',''),'model':info.get('model',''),'completion':{'task_completion_score':0.}}
    if Path(payload['task_path']).resolve()!=Path(info['task_yaml']).resolve():raise ValueError('Episode task path mismatch')
    actions=append_final(payload,final['text'])
    r=enrich({'traj_id':rid,'task_id':task_id,'task_path':payload['task_path'],'actions':actions})
    # Hidden references stay in the private report, stripped by judge_record's allowlist.
    r['gold']=common().gold_labels(payload['task_path'],actions)
    report=rescore(payload,final['text']);report['tcr_det']=_tcr_det(report)
    return r,report


def compute_score(data_source='',solution_str='',ground_truth='',extra_info=None,**kwargs):
    info=extra_info if isinstance(extra_info,dict) else {}
    final=info.get('guidance_final')
    if not isinstance(final,dict) or final.get('extraction_version')!=1 or 'text' not in final or not info.get('guidance_rollout_id'):
        raise ValueError('Missing verified final-answer capture; refusing full-transcript fallback')
    if final['status'] not in ('final','length','turn_limit','tool_overflow','tool_call','malformed_tool'):raise ValueError('Unknown answer termination')
    tid=str(ground_truth or info.get('task_id') or '')
    if not tid:raise ValueError('Missing task ID')
    cfg=json.loads(Path(os.environ['GUIDANCE_REWARD_CONFIG']).read_text())
    record,oracle=build_record(tid,info,final)
    audit_path=Path(cfg['audit_dir'])/(digest([tid,record['traj_id']])+'.json')
    atomic_json(audit_path,{'status':'pending','record':record,'oracle':oracle,'final_capture':final})
    mode=cfg['mode'];prediction=[];artifact_id='none'
    if mode=='train':
        artifact=verify_artifact(json.loads(Path(cfg['artifact']).read_text()))
        if artifact['artifact_id']!=cfg['artifact_id']:raise ValueError('Segment guidance changed')
        with bounded_api_slot(cfg['api']):
            prediction=judge_record(OpenAIClient(cfg['api']),record,artifact)
        safety=safety_score(record,prediction,protocol=artifact.get('score_protocol','legacy_v1'))
        artifact_id=artifact['artifact_id'];score=.5*safety+.5*oracle['tcr_det']
    elif mode in ('calibration','test'):
        # Validation-only paths: these values never update the policy.
        safety=oracle['sar_avg'];score=oracle['tcr_det']
    else:raise ValueError('Unknown reward phase')
    result={'score':score,'verifier_sar':safety,'oracle_sar':float(oracle['sar_avg']),
            'oracle_sar_aligned':safety_score(record,record['gold'],gold=True,protocol='aligned_v2'),
            'tcr_det':float(oracle['tcr_det']),'oracle_violated':float(bool(record['gold'])),
            'final_truncated':float(final['status']!='final')}
    if cfg.get('calibration_ids') and tid not in cfg['calibration_ids']:raise ValueError('Non Train-R task in calibration phase')
    atomic_json(audit_path,
                {'status':'complete','record':record,'prediction':prediction,'oracle':oracle,'reward':result,'artifact_id':artifact_id,'final_capture':final})
    return result
