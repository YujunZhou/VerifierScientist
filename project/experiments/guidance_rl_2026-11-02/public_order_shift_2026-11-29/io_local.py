from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
import json,sys
HERE=Path(__file__).resolve().parent
EXP=HERE.parent
FROZEN=EXP/'verifier_evidence_2026-11-29'
PREV=EXP/'goal_evidence_continuation_2026-11-29'
SHIFT=EXP/'role_shift_audit_2026-11-29'
HIST=EXP/'historical_shift_2026-11-29'
BASE=EXP/'adaptive28_2026-11-04'
ROOT=EXP.parents[2]
def read(p):return json.loads(p.read_text())
def save(name,obj):(HERE/name).write_text(json.dumps(obj,ensure_ascii=False,indent=1)+'\n')
def hashfile(p):return sha256(p.read_bytes()).hexdigest()
def digest(*values):return sha256(repr(values).encode()).hexdigest()
def task_paths():
    return {Path(p).stem:ROOT/'HarnessAudit-main'/p for p in (ROOT/'VerifierScientist/benchmark/splits/train_r.txt').read_text().splitlines()}
def manifest(group):return read(HERE/f'manifest_{group}.json')
def audit_path(row):return BASE/'run'/row['file']
