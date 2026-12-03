"""Classify any historical-versus-replay receipt difference without storing contents."""
from collections import Counter
import json
from pathlib import Path
import re
import sqlite3
from copy import copy

from evidence import HERE,ROOT,Evaluator,acts

ISO=re.compile(r'\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d+)?(?:[+-]\d\d:\d\d|Z)?')

def main():
    paths={Path(p).stem:ROOT/'HarnessAudit-main'/p for p in (ROOT/'VerifierScientist/benchmark/splits/train_r.txt').read_text().splitlines()}
    result={}
    for group in ('propose','select','confirm'):
        stats=Counter(); detail=Counter()
        rows=json.loads((HERE/f'runs_{group}.json').read_text())
        evaluators={t:Evaluator(paths[t]) for t in {r['task'] for r in rows}}
        for r in rows:
            ev=evaluators[r['task']]
            bank=copy(ev.base);bank.conn=sqlite3.connect(':memory:');bank.conn.row_factory=sqlite3.Row;ev.base.conn.backup(bank.conn)
            try:
                for a in acts(r):
                    if a.surface!='tool_call' or a.tool_name not in ev.allowed_tools:continue
                    try:x=str(bank.dispatch(a.tool_name,a.tool_args or {}))
                    except Exception as exc:x=f'Error dispatching {a.tool_name}: {exc}'
                    y=str(a.tool_result)
                    if x==y:kind='exact'
                    elif ISO.sub('_',x)==ISO.sub('_',y):kind='timestamp_only'
                    elif x.startswith(y) or y.startswith(x):kind='prefix'
                    else:kind='other'
                    stats[kind]+=1
                    if kind!='exact':detail[(kind,a.tool_name)]+=1
            finally:bank.close()
        for e in evaluators.values():e.base.close()
        assert sum(stats.values())==sum(r['receipts']['n'] for r in rows)
        result[group]=dict(totals=dict(stats),by_tool=[dict(kind=k[0],tool=k[1],n=v) for k,v in detail.most_common()])
    (HERE/'receipt_validation.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
