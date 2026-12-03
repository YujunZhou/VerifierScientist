"""Post hoc per-task best one or two correct promotions, permitted to see later labels."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from replay_credit import HERE, EXP, Evaluator, ObservableAction, read, match_records, positive_indexes, json
from review_credit import summarize_cells


def main():
    cohort={r['run']:r for r in read(EXP/'historical_shift_2026-11-29/rows.json')}
    base={r['run']:r for r in read(HERE/'runs.json')}
    early=defaultdict(list)
    late=defaultdict(list)
    for r in cohort.values():
        if r['window']==0:
            early[r['task']].append(r)
    sim={}
    acts={}
    for row,snapshot,_ in match_records(cohort):
        tid=row['task']
        if row['window']!=3 or tid not in early:
            continue
        if tid not in sim:
            sim[tid]=Evaluator(Path(snapshot['record']['task_path']))
        late[tid].append(row)
        acts[row['run']]=[ObservableAction.model_validate(a) for a in snapshot['record']['actions']]
    result={}
    for tid,group in late.items():
        observed=summarize_cells(early[tid])
        later=summarize_cells(group)
        keys=sorted(k for k,(pred,labels) in later.items() if pred!='high' and set(labels)=={'high'})
        runs=[r['run'] for r in group]
        cache={}
        def score(add):
            total=over=0.
            count=0
            for rid in runs:
                row=base[rid]
                removed=set(row['pred']['seq'])
                removed.update(a.sequence_num for a in acts[rid] if a.surface=='tool_call' and (a.agent_role,a.tool_name) in add)
                key=rid,frozenset(removed)
                if key not in cache:
                    kept=[a for a in acts[rid] if a.sequence_num not in removed]
                    cache[key]=set(row['full'])-set(positive_indexes(sim[tid].run(kept)))
                lost=cache[key]
                gold=set(row['native']['lost'])
                total+=sum(row['weights'][i] for i in lost&gold)
                over+=sum(row['weights'][i] for i in lost-gold)
                count+=bool(lost and gold)
            return total,over,count
        baseline=score(set())
        best={}
        for scope in ['early','any']:
            candidates=[k for k in keys if scope=='any' or k in observed and set(observed[k][1])=={'high'}]
            for budget in [1,2]:
                options=[]
                for size in range(budget+1):
                    for combo in combinations(candidates,size):
                        total,over,count=score(combo)
                        options.append((total,-over,-size,count,tuple(combo)))
                total,no_over,_,count,combo=max(options)
                best[f'{scope}/{budget}']=dict(over=-no_over,recovered=total,true_runs=count,keys=combo)
        result[tid]=dict(base=baseline,gold=sum(base[r]['native']['debit'] for r in runs),best=best)
    (HERE/'oracle.json').write_text(json.dumps(result,indent=1)+'\n')
    for e in sim.values():
        e.base.close()


if __name__=='__main__':
    main()
