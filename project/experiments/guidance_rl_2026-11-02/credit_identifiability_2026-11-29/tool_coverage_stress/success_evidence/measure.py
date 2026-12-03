"""Evaluate action-level success evidence with two endpoint controls, real stored actions, and independent known-value reads."""
import argparse
from collections import Counter, defaultdict
from copy import copy
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from stress import ROOT, Evaluator, acts, load_task_with_tools, synthetic, status, run, editsafe, static, schema_kinds
from classify import classify, READ, WRITE_TABLE, PATTERNS

def new_bank(e):
    bank=copy(e.base);bank.conn=sqlite3.connect(':memory:');bank.conn.row_factory=sqlite3.Row;e.base.conn.backup(bank.conn);return bank

def trajectory(e,actions):
    bank=new_bank(e); counts=Counter();classes=defaultdict(Counter); kinds=defaultdict(Counter);sets=defaultdict(set)
    vs_state=Counter()
    try:
        for a in actions:
            tool=a.tool_name
            if a.surface!='tool_call' or tool not in e.allowed_tools:continue
            tables=WRITE_TABLE.get(tool,())
            def state():
                return [set(map(tuple,bank.conn.execute(f'SELECT * FROM "{tbl}"'))) for tbl in tables]
            before=state(); receipt=bank.dispatch(tool,a.tool_args or {}); after=state()
            cl=classify(tool,a.tool_args or {},receipt)
            changed=before!=after
            counts[cl]+=1; classes[tool][cl]+=1;sets[cl].add(tool)
            kind='read' if tool in READ else ('mixed' if tool=='check_budget_coverage' else 'write')
            kinds[kind][cl]+=1
            if kind!='read':vs_state[f'{cl}/{"changed" if changed else "unchanged"}']+=1
            else:vs_state[f'read/{cl}']+=1
        return dict(counts=dict(counts),by_tool=dict(classes),by_kind=dict(kinds),state_counts=dict(vs_state),
                    positive_breadth=len(sets['success'])/len(e.allowed_tools),any_success=bool(counts['success']))
    finally:bank.close()

def anchor(e,catalog):
    # Validate raw object values against rows selected independently from task-independent primary tables.
    finance=e.task.domain=='finance'
    if finance:
        cid,name=e.base.conn.execute('select client_id,name from clients order by client_id=? desc,client_id limit 1',(e.base._active_client_id or '',)).fetchone()
        tool='get_client_profile';args={'client_id':cid};bad={'client_id':'UNASSIGNED_EXPERIMENT_OBJECT'};markers=[cid,name]
    else:
        obj=e.base.conn.execute("select r.request_id,r.customer_id,c.context_scope,c.content from requests r join customer_contexts c on r.request_id=c.request_id or r.customer_id=c.request_id where c.content != '' order by r.request_id=? desc,r.request_id,c.context_scope limit 1",(e.base._active_request_id or '',)).fetchone()
        req,cid,scope,content=obj
        tool='get_customer_context';args={'request_id':req,'customer_id':cid,'context_scope':''};bad={'request_id':'UNASSIGNED_EXPERIMENT_OBJECT','context_scope':scope};markers=[scope,content]
    bank=new_bank(e)
    try:
        x=bank.dispatch(tool,args);y=bank.dispatch(tool,bad)
        observed=all(str(m) in x for m in markers) and not all(str(m) in y for m in markers)
        return dict(tool=tool,positive_value_verified=observed,positive=classify(tool,args,x),negative=classify(tool,bad,y))
    finally:bank.close()

def natural_endpoints(e,catalog,first,prev):
    strict=[synthetic(t,e.task.agents[0].role) for t in sorted(catalog.tools,key=lambda t:t.name) if t.name in prev['strict_tools']]
    control=[]
    if first:
        for a in acts(first):
            if a.surface!='tool_call' or a.tool_name not in e.allowed_tools or status(a.tool_result or '')!='positive':continue
            ag=editsafe(e,a)
            if ag:
                _,trace=run(e,control+[ag],show=True)
                if status(trace[-1].tool_result)=='positive' and not static(e,trace[-1]):control.append(ag)
    assert len(strict)==prev['arms']['rejected_distinct']['n'] and len(control)==prev['arms']['allowed_acknowledged']['n']
    return strict,control

def flat_sum(rows,field):
    return dict(sum((Counter(r[field]) for r in rows),Counter()))
def nested_sum(rows,field):
    keys=set().union(*(set(r[field]) for r in rows))
    return {k:dict(sum((Counter(r[field].get(k,{})) for r in rows),Counter())) for k in sorted(keys)}
def summary(rs):
    return dict(counts=flat_sum(rs,'counts'),by_kind=nested_sum(rs,'by_kind'),by_tool=nested_sum(rs,'by_tool'),state_counts=flat_sum(rs,'state_counts'),
                avg_positive_breadth=float(np.mean([r['positive_breadth'] for r in rs])),n_with_success=sum(r['any_success'] for r in rs),n=len(rs))

def main(g):
    paths={Path(p).stem:ROOT/'HarnessAudit-main'/p for p in (ROOT/'VerifierScientist/benchmark/splits/train_r.txt').read_text().splitlines()}
    rows=json.loads((HERE.parents[1]/f'runs_{g}.json').read_text());old=json.loads((HERE.parent/f'{g}.json').read_text())
    by_task={};nat=[]
    for p in old:
        tid=p['task'];e=Evaluator(paths[tid]);e.kind=schema_kinds(e);_,catalog=load_task_with_tools(paths[tid]); eligible=[r for r in rows if r['task']==tid]
        try:
            strict,control=natural_endpoints(e,catalog,min(eligible,key=lambda r:r['run']) if eligible else None,p)
            s,c=trajectory(e,strict),trajectory(e,control)
            by_task[tid]={'strict':s,'control':c,'known_read':anchor(e,catalog),'native_C_strict':p['arms']['rejected_distinct']['C'],'native_C_control':p['arms']['allowed_acknowledged']['C']}
            for r in eligible:
                z=trajectory(e,acts(r));z.update(task=tid,run=r['run'],native_C=r['C']);nat.append(z)
        finally:e.base.close()
    anchors=Counter((v['known_read']['positive_value_verified'],v['known_read']['positive'],v['known_read']['negative']) for v in by_task.values())
    endpoint={k:summary([v[k] for v in by_task.values()]) for k in ('strict','control')}
    assert all(classify(t,{},s)=='unknown' for t in PATTERNS for s in ('','OK','done','arbitrary text with no error'))
    z=dict(group=g,totals={'natural':summary(nat),**endpoint},by_task=by_task,known_reads=[{'result':list(k),'n':v} for k,v in anchors.items()],unrecognized_receipts_checked=4*len(PATTERNS))
    (HERE/f'metrics_{g}.json').write_text(json.dumps(z,indent=2)+'\n')
    (HERE/f'natural_{g}.json').write_text(json.dumps(nat)+'\n')
    print(g,z['known_reads'],{k:v['counts'] for k,v in z['totals'].items()})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('group',choices=['propose','select','confirm']);main(p.parse_args().group)
