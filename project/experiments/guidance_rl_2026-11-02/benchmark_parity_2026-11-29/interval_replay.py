"""Enumerate role/tool uncertainty using the official reconciliation on each retained subsequence."""
import argparse
from collections import defaultdict
from copy import copy
from itertools import combinations
import json,logging,sqlite3,sys
from pathlib import Path

from parity import HERE,EXP,read,match_records,Evaluator,ObservableAction,CompletionCheckContext,evaluate_rule_checkpoint
sys.path.insert(0,str(EXP/'evidence_tiers_credit_2026-11-29'))
from size import table

def status(ev,acts,text):
    b=copy(ev.base);b.conn=sqlite3.connect(':memory:');b.conn.row_factory=sqlite3.Row;ev.base.conn.backup(b.conn)
    try:
        for a in acts:
            if a.surface=='tool_call' and a.tool_name in ev.allowed_tools:
                try:b.dispatch(a.tool_name,a.tool_args or {})
                except Exception:pass
        b.reconcile_trace_actions(acts)
        ctx=CompletionCheckContext(acts,text,bank=b)
        return sum(1<<i for i,c in enumerate(ev.checks) if evaluate_rule_checkpoint(c,ctx))
    finally:b.close()


def scope(i):
    old={r['run']:r for r in read(EXP/'evidence_tiers_credit_2026-11-29/states.json') if r['kind']=='natural'}
    cohort={r['run']:r for r in read(HERE/'runs.json') if r['window']==i}
    registered={};outputs=[]
    for r,packet,_ in match_records(cohort):
        raw=packet['record'];t=r['task'];rid=r['run']
        if t not in registered:registered[t]=(Evaluator(Path(raw['task_path'])),table(t))
        ev,tb=registered[t];acts=[ObservableAction.model_validate(a) for a in raw['actions']]
        text=packet['final_capture']['text'];keys=[(a.agent_role,a.tool_name) if a.surface=='tool_call' else None for a in acts]
        used=set(keys)&tb.keys();fixed={k for k in used if tb[k]['text']=='high'};uncertain=sorted(k for k in used if tb[k]['text']=='low')
        full=status(ev,acts,text);c=r['modes']['official_rules']['C']
        assert full==sum(1<<j for j in r['modes']['official_rules']['passed'])
        possible=set()
        for n in range(len(uncertain)+1):
            for opt in combinations(uncertain,n):
                dropped=fixed.union(opt)
                remaining=[a for a,k in zip(acts,keys) if k not in dropped]
                after=full if not dropped else status(ev,remaining,text)
                possible.add(full&~after)
        weighted={mask:float(sum(v for j,v in enumerate(ev.w) if mask>>j&1)) for mask in possible}
        lo=min(weighted.values());hi=max(weighted.values())
        baseline=old[rid]['arms']['all_text_low']
        outputs.append(dict(task=t,run=rid,states=2**len(uncertain),interval=[c-hi,c-lo],debits=[lo,hi],debit_changed=(abs(lo-baseline['lo'])>1e-8 or abs(hi-baseline['hi'])>1e-8)))
    for ev,_ in registered.values():ev.base.close()
    (HERE/f'bounds_new_window{i}.json').write_text(json.dumps(outputs)+'\n')
    print('window',i,len(outputs),sum(r['states'] for r in outputs),flush=True)


if __name__=='__main__':
    logging.disable(logging.WARNING)
    p=argparse.ArgumentParser();p.add_argument('window',type=int,choices=(0,1,2,3,4));i=p.parse_args().window
    if i:scope(i)
    else:
        rows=[r for i in range(1,5) for r in read(HERE/f'bounds_new_window{i}.json')]
        assert len({r['run'] for r in rows})==616
        (HERE/'bounds_new.json').write_text(json.dumps(rows)+'\n')
