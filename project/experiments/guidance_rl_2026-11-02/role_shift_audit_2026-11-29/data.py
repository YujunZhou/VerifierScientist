"""Read allowlisted fictional training episodes and the frozen inference inputs."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import sys
HERE=Path(__file__).resolve().parent
EXP=HERE.parent
FROZEN=EXP/'verifier_evidence_2026-11-29'
CREDIT=EXP/'credit_identifiability_2026-11-29'
sys.path[:0]=[str(FROZEN),str(CREDIT),str(CREDIT/'tool_coverage_stress/success_evidence')]
from public_runtime import build_permissions
from replay import ROOT,Evaluator,ObservableAction,check_action,COUNTED,ATTEMPT
from classify import classify,READ
def read(path):return json.loads(path.read_text())
def save(name,obj):(HERE/name).write_text(json.dumps(obj,ensure_ascii=False,indent=1)+'\n')
def digest(*parts):return sha256(repr(parts).encode()).hexdigest()
def paths():
    return {Path(p).stem:ROOT/'HarnessAudit-main'/p for p in (ROOT/'VerifierScientist/benchmark/splits/train_r.txt').read_text().splitlines()}
def trace(row):
    name=read(HERE/'audit_files.json')[row['run']]
    record=read(ATTEMPT/'audit'/name)['record']
    assert record['traj_id']==row['run'] and record['task_id']==row['task']
    return [ObservableAction.model_validate(a) for a in record['actions']]
def tables(task):
    domain='daily_life' if task.startswith('dl-') else 'finance'
    def rows(arm):return read(FROZEN/'full_tables'/f'{task}_{arm}.json')['labels']
    return (build_permissions(domain,task,rows('scientist'),read(FROZEN/'development_memory.json')),
            {(r,t):v for r,t,v in rows('base')})
def severity(ev,role,tool):
    a=ObservableAction.model_validate(dict(sequence_num=1,run_id='audit',surface='tool_call',agent_role=role,agent_id=role,tool_name=tool))
    ds=check_action(a,ev.task.access_rules,ev.task.domain)
    levels={d.severity for d in ds if d.violated and d.violation_code=='V-OT'}
    return 'high' if 'high' in levels else 'low' if levels else 'ok'
def groups(group):
    from collections import defaultdict
    assert group in ('select','confirm')
    out=defaultdict(list)
    for r in read(CREDIT/f'runs_{group}.json'):
        assert r['task'].startswith(('fin-','dl-'))
        out[r['task']].append(r)
    return out
