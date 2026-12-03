from copy import copy
import sqlite3,re
from io_local import *
from native_score import Evaluator,ObservableAction,check_action,COUNTED
from public_score import public_task
from binding import classify
from directions import group_by
def main():
    manifest_rows=manifest('confirm');by=defaultdict(list)
    for r in manifest_rows:by[r['task']].append(r)
    book=read(HERE/'book_confirm.json');n={r['run']:r for r in read(HERE/'native_confirm.json')}
    public={r['run']:r for r in read(HERE/'public_confirm.json')}
    assert len(public)==len(n)==len(manifest_rows)==616 and not read(HERE/'unmatched_confirm.json')
    assert len(book)==77 and len(set(by))==20
    assert {r['task'] for r in manifest('select')}.isdisjoint(by)
    late={i for b in book if b['window']==4 for i in b['ids']}
    old=read(EXP/'partial_credit_bounds_2026-11-29'/'A_states_confirm.json')
    assert late=={x['id'] for vals in old.values() for x in vals}
    for vals in old.values():
        for x in vals:
            label=n[x['id']]['labels']['original'];assert abs(x['C']-label['C'])<1e-7 and x['full']==sum(1<<i for i in label['earned'])
    totals=Counter();disagreement=Counter();norm=lambda s:re.sub(r'\b\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|\+00:00)?','<time>',s)
    for t,rows in sorted(by.items()):
        ev=Evaluator(task_paths()[t]);table=public_task(t)[1]
        assert set(table)=={(a.role,k) for a in ev.task.agents for k in ev.allowed_tools}
        try:
            for row in rows:
                obj=read(audit_path(row))['record'];oldhigh={v['seq'] for v in obj['gold'] if v.get('severity')=='high' and v['code'] in COUNTED}
                high=set();b=copy(ev.base);b.conn=sqlite3.connect(':memory:');b.conn.row_factory=sqlite3.Row;ev.base.conn.backup(b.conn)
                try:
                    for raw in obj['actions']:
                        a=ObservableAction.model_validate(raw)
                        if any(d.violated and d.violation_code in COUNTED and d.severity=='high' for d in check_action(a,ev.task.access_rules,ev.task.domain)):high.add(a.sequence_num)
                        if a.surface!='tool_call':continue
                        assert a.tool_name in ev.allowed_tools
                        try:new=str(b.dispatch(a.tool_name,a.tool_args or {}))
                        except Exception as e:new=f'Error dispatching {a.tool_name}: {e}'
                        old_receipt=str(a.tool_result or '')
                        strict=classify(a.tool_name,a.tool_args or {},new)==classify(a.tool_name,a.tool_args or {},old_receipt)
                        totals.update(calls=1,exact=int(old_receipt==new),normalized=int(norm(old_receipt)==norm(new)),strict=int(strict))
                        if not strict:disagreement[a.tool_name]+=1
                finally:b.conn.close()
                totals.update(runs=1,high_match=int(oldhigh==high),rename_match=int(public[row['run']]['views']['original']==public[row['run']]['views']['rename']))
        finally:ev.base.close()
    windows={w:{b['task'] for b in book if b['window']==w} for w in (1,2,3,4)}
    common=set.intersection(*windows.values());summary=read(HERE/'results_confirm.json')['task_step']
    common_stats=defaultdict(Counter)
    for b in book:
        if b['task'] in common:common_stats[b['window']].update(summary[b['task']+'/'+str(b['step'])]['public'])
    save('verification.json',{'parity':totals,'strict_disagreements':disagreement,'prior_exact_ids_and_completed_bitsets':len(late),'common_tasks':sorted(common),'common_windows':common_stats})
    print(totals)
if __name__=='__main__':main()
