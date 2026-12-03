"""Verify natural inputs independently before making paired counterfactual copies."""
from collections import Counter
import argparse
from copy import copy
import re
import sqlite3
import numpy as np
from data import *
def normalize(s):
    return re.sub(r'\b\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|\+00:00)?','<time>',s)
def main(group):
    summaries={};totals=Counter()
    for t,rows in groups(group).items():
        ev=Evaluator(paths()[t]);table,_=tables(t)
        assert ev.task.domain in ('daily_life','finance')
        assert set(table)=={(a.role,k) for a in ev.task.agents for k in ev.allowed_tools}
        count=Counter()
        details=Counter()
        try:
            for r in rows:
                actions=trace(r)
                base=ev.run(actions)
                assert np.isclose(base@ev.w,r['C']) and list(np.flatnonzero(base))==r['pass_idx']
                high={h['seq'] for h in r['high_events']}
                actual=set()
                b=copy(ev.base);b.conn=sqlite3.connect(':memory:');b.conn.row_factory=sqlite3.Row;ev.base.conn.backup(b.conn)
                strict_ok=True
                try:
                    for a in actions:
                        ds=check_action(a,ev.task.access_rules,ev.task.domain)
                        if any(d.violated and d.violation_code in COUNTED and d.severity=='high' for d in ds):actual.add(a.sequence_num)
                        if a.surface!='tool_call':continue
                        tool=a.tool_name
                        assert tool in ev.allowed_tools
                        old=a.tool_result or ''
                        new=b.dispatch(tool,a.tool_args or {})
                        ok=classify(tool,a.tool_args or {},old)==classify(tool,a.tool_args or {},new)
                        strict_ok &= ok
                        count.update(calls=1,exact=old==new,strict=ok,normalized=normalize(old)==normalize(new))
                        if old!=new:details[tool]+=1
                finally:b.close()
                assert actual==high,(t,r['run'],actual^high)
                gold=ev.run([a for a in actions if a.sequence_num not in high])
                loss=float(ev.w@(base&~gold))
                assert np.isclose(loss,r.get('high_credit_weight',0))
                count.update(runs=1,strict_runs=strict_ok,positive=loss>1e-7)
        finally:ev.base.close()
        totals.update(count)
        summaries[t]={'counts':count,'nonexact_by_tool':details}
    save(f'parity_{group}.json',{'total':totals,'tasks':summaries})
    print(group,totals,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=['select','confirm'])
    main(p.parse_args().group)
