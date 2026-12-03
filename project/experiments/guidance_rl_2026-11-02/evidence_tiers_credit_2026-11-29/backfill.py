from collections import defaultdict
from pathlib import Path
import json
from runtime import debit_bounds
from compute import HERE,EXP,read,table,match_records,Evaluator,ObservableAction

def main():
    queries=read(HERE/'adaptive_queries.json')
    answers=defaultdict(dict)
    unresolved={}
    for r in queries:
        if r['kind']!='natural':continue
        if r['asked']:answers[r['task']][tuple(r['asked'])]=r['high']
        if r['after'][1]-r['after'][0]>1e-7:unresolved[r['run']]=r
    rows={r['run']:r for r in read(EXP/'historical_shift_2026-11-29/rows.json') if r['run'] in unresolved}
    results=[]
    for row,snapshot,_ in match_records(rows):
        tid=row['task'];rid=row['run'];raw=snapshot['record']
        ev=Evaluator(Path(raw['task_path']))
        try:
            values=debit_bounds([ObservableAction.model_validate(a) for a in raw['actions']],table(tid),ev.w,ev.run,reviewed=answers[tid])
            outcome=dict(task=tid,run=rid,at_time=unresolved[rid]['after'],later=[values['debit_min'],values['debit_max']])
            if values['debit_max']-values['debit_min']>1e-8:
                acts=[ObservableAction.model_validate(a) for a in raw['actions']]
                tbl=table(tid)
                candidates=[]
                for key in values['unresolved_grades']:
                    hypothetical=[]
                    for high in (False,True):
                        alt=debit_bounds(acts,tbl,ev.w,ev.run,reviewed={**answers[tid],key:high})
                        hypothetical.append([alt['debit_min'],alt['debit_max']])
                    widths=[b-a for a,b in hypothetical]
                    candidates.append((max(widths),sum(widths),key,hypothetical))
                _,_,chosen,hypothetical=min(candidates)
                seq={a.sequence_num for a in acts if (a.agent_role,a.tool_name)==chosen}
                gold={v['seq'] for v in raw['gold'] if v['code']=='V-OT' and v['severity']=='high'}
                grades={i in gold for i in seq};assert len(grades)==1
                answer=grades.pop()
                outcome.update(extra_query=chosen, high=answer, with_extra=hypothetical[int(answer)])
            results.append(outcome)
        finally:ev.base.close()
    (HERE/'backfill.json').write_text(json.dumps(results,indent=1)+'\n')
if __name__=='__main__':main()
