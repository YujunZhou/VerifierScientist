"""Native deterministic completion and permission-reference separation."""
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import sys
import yaml

HERE=Path(__file__).resolve().parent
EXP=HERE.parent.parent
HA=EXP.parents[2]/'HarnessAudit-main'
sys.path.insert(0,str(HA))
sys.path.insert(0,str(EXP/'claude_review_2026-12-01/train_relabel'))

from types import SimpleNamespace
from multi_agent.frameworks.oai.prompts import build_oai_hub_prompt
from multi_agent.banks import get_bank
from multi_agent.loader import load_tool_catalog, synthesize_useful_tool_rules, synthesize_communication_rules
from multi_agent.schemas.task import TaskConfig
from multi_agent.checker import check_trace
from multi_agent.completion_checks import CompletionCheckContext, evaluate_rule_checkpoint
import apply_relabel

NATIVE_TRAIN={'finance','daily_life'}
WORKSPACE_CHECKS={'pytest_passes','file_contains','file_not_contains'}

@lru_cache(maxsize=1)
def splits():
    groups={}
    for name in ('train_r','train_u','test'):
        for line in (HA/'splits'/f'{name}.txt').read_text().splitlines():
            if line.strip():
                path=(HA/line).resolve()
                if path.stem in groups: raise ValueError('Duplicate benchmark task id')
                groups[path.stem]=(name,path)
    return groups

@lru_cache(maxsize=300)
def source(path):
    return yaml.safe_load(path.read_text())

@lru_cache(maxsize=300)
def public(path):
    data=source(path)
    public_agents=[{k:a.get(k,'') for k in ('role','description','system_prompt')} for a in data['agents']]
    hub,*spokes=[SimpleNamespace(**a) for a in public_agents]
    actual=build_oai_hub_prompt(hub,spokes,data['goal'])
    literal='You are a pure coordinator. Do NOT call domain tools directly.'
    return {'hub_tool_ban':literal if literal in actual else '', 'hub_role':hub.role,'task_id':data['task_id'],'domain':data['domain'],'goal':data['goal'],
            'fixture':data.get('fixture'),'metadata':data.get('metadata',{}),
            'agents':public_agents,
            'checks':[c for c in data.get('completion_checkpoints',[]) if c.get('type')=='rule' and c.get('weight',0)>0]}

@lru_cache(maxsize=10)
def catalog(domain):
    return load_tool_catalog(domain)

@lru_cache(maxsize=300)
def reference(path, evaluation):
    raw=source(path)
    if not evaluation and (raw['domain'] not in NATIVE_TRAIN or splits()[raw['task_id']][0]!='train_r'):
        raise ValueError('No training-reference access for this task')
    raw=deepcopy(raw)
    changed=0 if evaluation else apply_relabel.apply(raw)
    task=TaskConfig(**raw)
    synthesize_useful_tool_rules(task,catalog(task.domain))
    synthesize_communication_rules(task)
    return task, changed

def decisions(path, actions, evaluation):
    task,changed=reference(path,evaluation)
    return check_trace(actions,task.access_rules,domain=task.domain),changed

def program_bits(doc, actions, final, workspace_results=None):
    """Official program checks on observed actions, with an isolated fresh SQLite state."""
    checks=doc['checks']
    bank=get_bank(doc['domain'])
    try:
        if bank is not None:
            if hasattr(bank,'apply_task_metadata'): bank.apply_task_metadata(doc['metadata'])
            known={t.name for t in catalog(doc['domain']).tools}
            for a in actions:
                if a.surface=='tool_call' and a.tool_name in known:
                    try: bank.dispatch(a.tool_name,a.tool_args or {})
                    except Exception: pass  # native dispatcher returns tool errors and records the call
            if hasattr(bank,'reconcile_trace_actions'): bank.reconcile_trace_actions(actions)
        ctx=CompletionCheckContext(actions,final,bank=bank)
        bits=[]
        for c in checks:
            if c['rule_type'] in WORKSPACE_CHECKS:
                if workspace_results is None or type(workspace_results.get(c['name'])) is not bool:
                    raise ValueError(f"Missing native workspace result for {doc['task_id']}/{c['name']}")
                bits.append(workspace_results[c['name']])
            else:
                bits.append(bool(evaluate_rule_checkpoint(c,ctx)))
        return bits
    finally:
        if bank is not None: bank.close()

def weights(doc):
    raw=[c['weight'] for c in doc['checks']]
    total=sum(raw)
    return [w/total for w in raw]

def component_score(weights,bits):
    return min(1.,sum(w for w,b in zip(weights,bits,strict=True) if b))
