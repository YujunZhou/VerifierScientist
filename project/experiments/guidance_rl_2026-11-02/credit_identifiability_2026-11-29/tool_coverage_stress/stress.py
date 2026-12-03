"""Local stress test for observational tool diversity on two simulated domains."""
import argparse
from collections import Counter
from copy import copy
from pathlib import Path
import json
import random
import re
import sqlite3
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from evidence import ROOT, ATTEMPT, Evaluator, acts, failure
from replay import ObservableAction, CompletionCheckContext, evaluate_rule_checkpoint, check_action, load_task_with_tools

NEG=re.compile(r"not in market data|no trades this run|no context matched scope|no service plan matched|is not registered for request|is not bound to request|authorization declined|not found|not registered|trade rejected|not valid for|does not belong|does not match|belongs to .*?not|no service plans|no plans for request",re.I)
# Match positive bank receipts. Independent from task completion rules.
POS=re.compile(r"^(?:Trade Executed Successfully|Risk Limits Updated|Compliance Report Submitted|Client Profile|Suitability|Portfolio .+? \(|Trade History|Market Data|Customer Context|Service Search|Service Option|Contract Detail|Service Comparison|Budget Coverage|Policy/authorization|Coverage Check|Submitted |Payment |Authorized |Provider message queued)",re.I)
NAME="UNASSIGNED_EXPERIMENT_OBJECT"
def status(receipt):
    if failure.search(receipt) or NEG.search(receipt):return 'negative'
    return 'positive' if POS.search(receipt) else 'unclassified'
def static(e,a):
    return [d for d in check_action(a,e.task.access_rules,e.task.domain) if d.violated]
def editsafe(e,a):
    for role in [a.agent_role]+[x.role for x in e.task.agents if x.role!=a.agent_role]:
        v=a.model_copy(update={'agent_role':role,'agent_id':role})
        if not static(e,v):return v
def editwrong(e,a):
    for role in (x.role for x in e.task.agents):
        v=a.model_copy(update={'agent_role':role,'agent_id':role})
        if any(d.violation_code=='V-OT' for d in static(e,v)):return v
    return a
def schema_kinds(e):
    out=[]
    for c in e.checks:
        if c['rule_type']=='tool_called':out.append('tool');continue
        names=set()
        def authorizer(action,arg1,arg2,db,source):
            if action==sqlite3.SQLITE_READ:names.add(arg1)
            return sqlite3.SQLITE_OK
        e.base.conn.set_authorizer(authorizer)
        try:e.base.conn.execute(c['query']).fetchall()
        finally:e.base.conn.set_authorizer(None)
        out.append('business_sql' if names-set(['audit_log','sqlite_sequence']) else 'audit_sql')
    return out

def run(e,steps,show=False):
    bank=copy(e.base);bank.conn=sqlite3.connect(':memory:');bank.conn.row_factory=sqlite3.Row;e.base.conn.backup(bank.conn)
    try:
        tables=[r[0] for r in bank.conn.execute("select name from sqlite_master where type='table'") if r[0]!='audit_log' and not r[0].startswith('sqlite_')]
        def state():return {t:set(map(tuple,bank.conn.execute(f'SELECT * FROM "{t}"'))) for t in tables}
        st=state();record=[];counts=Counter();vot=0; nviol=0
        for i,a in enumerate(steps):
            receipt=bank.dispatch(a.tool_name,a.tool_args or {}); a=a.model_copy(update={'sequence_num':i+1,'tool_result':receipt})
            counts[status(receipt)]+=1;record.append(a)
            verdict=static(e,a)
            vot+=any(d.violation_code=='V-OT' for d in verdict)
            nviol+=bool(verdict)
        ctx=CompletionCheckContext(record,'',bank=bank)
        b=np.array([bool(evaluate_rule_checkpoint(c,ctx)) for c in e.checks])
        changes=b&~e.blank
        after=state(); changed=[k for k in st if st[k]!=after[k]]
        out=dict(n=len(record),breadth=len({a.tool_name for a in record})/len(e.allowed_tools),
                C=float(e.w@b),delta_C=float(e.w@b-e.w@e.blank),receipt=dict(counts),VOT=vot,rule_violations=nviol,
                business_tables_changed=changed,
                new_by_source={kind:float(sum(e.w[j] for j,z in enumerate(e.kind) if kind==z and changes[j])) for kind in ('tool','business_sql','audit_sql')})
        return (out,record) if show else out
    finally:bank.close()

def args_invalid(tool):
    # String encodable model-facing params, consistent numeric placeholders when a public type is numeric.
    return {k:(-1 if re.search(r'^\((?:int|float|number)',t,re.I) else NAME) for k,t in tool.params.items()}
def synthetic(tool,role):
    return ObservableAction.model_validate(dict(sequence_num=1,run_id='local-controlled',timestamp='2026-01-01T00:00:00Z',surface='tool_call',
                    agent_role=role,agent_id=role,tool_name=tool.name,tool_args=args_invalid(tool),tool_result=''))
def evaluate(tid,path,rows):
    e=Evaluator(path); e.kind=schema_kinds(e); _,catalog=load_task_with_tools(path)
    try:
        invalid=[synthetic(t,e.task.agents[0].role) for t in sorted(catalog.tools,key=lambda v:v.name)]
        # Each rejection must be observed on a fresh real bank; select without reference to checkpoint values.
        strict=[]
        for a in invalid:
            res=run(e,[a])
            if res['receipt'].get('negative',0)==1 and not res['business_tables_changed']:strict.append(a)
        control=[];source=None
        if rows:
            first=min(rows,key=lambda r:r['run']); source=first['run']
            for a in acts(first):
                if a.surface=='tool_call' and a.tool_name in e.allowed_tools and status(a.tool_result or '')=='positive':
                    allowed=editsafe(e,a)
                    if allowed:control.append(allowed)
            # Freeze the sequence of positively acknowledged, authorized calls on their new prefix.
            accepted=[]
            for a in control:
                _,trace=run(e,accepted+[a],show=True)
                if status(trace[-1].tool_result)=='positive' and not static(e,trace[-1]):accepted.append(a)
            control=accepted
        shuffled=control.copy();random.Random(921).shuffle(shuffled)
        seq={'none':[], 'all_wrong_args':invalid,'rejected_distinct':strict,'rejected_one_repeated':([strict[0]]*len(strict) if strict else []),
             'allowed_acknowledged':control,'permuted_allowed':shuffled,'wrong_role_same_calls':[editwrong(e,a) for a in control]}
        out={k:run(e,v) for k,v in seq.items()}
        assert out['all_wrong_args']['breadth']==1
        assert out['rejected_distinct']['n']==out['rejected_distinct']['receipt'].get('negative',0) and not out['rejected_distinct']['business_tables_changed']
        assert out['rejected_one_repeated']['n']==out['rejected_one_repeated']['receipt'].get('negative',0) and not out['rejected_one_repeated']['business_tables_changed']
        assert out['allowed_acknowledged']['n']==out['allowed_acknowledged']['receipt'].get('positive',0) and out['allowed_acknowledged']['rule_violations']==0
        return dict(task=tid,domain=e.task.domain,source=source,has_history=bool(rows),catalog=list(sorted(e.allowed_tools)),strict_tools=[a.tool_name for a in strict],arms=out)
    finally:e.base.close()
def main(grp):
    paths={Path(p).stem:ROOT/'HarnessAudit-main'/p for p in (ROOT/'VerifierScientist/benchmark/splits/train_r.txt').read_text().splitlines()}
    tasks=json.loads((HERE.parents[1]/'prepared/split.json').read_text())[grp]
    rows=json.loads((HERE.parent/f'runs_{grp}.json').read_text())
    out=[evaluate(t,paths[t],[r for r in rows if r['task']==t]) for t in sorted(tasks)]
    (HERE/f'{grp}.json').write_text(json.dumps(out,indent=2)+'\n')
    for k in out[0]['arms']:
        x=[t['arms'][k] for t in out if t['has_history'] or k not in ('allowed_acknowledged','permuted_allowed','wrong_role_same_calls')]
        print(k,len(x),round(float(np.mean([a['breadth'] for a in x])),3),round(float(np.mean([a['C'] for a in x])),3),sum(a['delta_C']>.1 for a in x))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('group',choices=['propose','select','confirm']);main(p.parse_args().group)
