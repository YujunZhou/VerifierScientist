"""Shared I/O for an archive-only study using the two training simulators."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
SHIFT=HERE.parent/'role_shift_audit_2026-11-29'
sys.path.insert(0,str(SHIFT))
from data import Evaluator,groups,trace,paths,tables,severity,digest
EPS=1e-8
def read(name):return json.loads((HERE/name).read_text())
def save(name,payload):(HERE/name).write_text(json.dumps(payload,ensure_ascii=False,indent=1)+'\n')
def key(a):return (a.agent_role,a.tool_name)
def bits(flags):return sum(1<<i for i,v in enumerate(flags) if v)
def value(mask,w):return sum(v for i,v in enumerate(w) if mask>>i&1)
def cell(k):return '/'.join(k)
def ci(bytask):
    a=np.array(bytask,dtype=float)
    samples=np.random.default_rng(39321).choice(a,(5000,len(a))).mean(axis=1)
    return [float(a.mean()),*np.quantile(samples,[.025,.975]).tolist()]
def limits(row,allowed=None):
    native=row['states']
    states=native if allowed is None else [native[i] for i in allowed]
    amounts=[value(v,row['w']) for v in states]
    return min(amounts),max(amounts)
