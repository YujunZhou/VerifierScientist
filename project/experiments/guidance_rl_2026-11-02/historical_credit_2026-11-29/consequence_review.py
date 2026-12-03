"""Cross-period audit allocation by the possible consequence of a cell, before asking its label."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import numpy as np
from summarize import summarize, sim_debit
from replay_credit import HERE, EXP, COUT, Evaluator, ObservableAction, read, match_records, positive_indexes, statuses
from review_credit import summarize_cells


def main():
    cohort = {r['run']:r for r in read(EXP/'historical_shift_2026-11-29/rows.json')}
    base = {r['run']:r for r in read(HERE/'runs.json')}
    groups = defaultdict(list)
    simulators, rubrics, actions = {}, {}, {}
    for row, snapshot, _ in match_records(cohort):
        tid, rid, window = row['task'], row['run'], row['window']
        if tid not in simulators:
            simulators[tid] = Evaluator(Path(snapshot['record']['task_path']))
            rubrics[tid] = read(COUT/f'{tid}.json')
        groups[window,tid].append(row)
        actions[rid] = [ObservableAction.model_validate(a) for a in snapshot['record']['actions']]
    plans = {}
    allplans = []
    for (window,tid), group in groups.items():
        if window == 3:
            continue
        cells = summarize_cells(group)
        candidates = [key for key in cells if cells[key][0]!='high']
        sim = simulators[tid]
        score = {key:[0.,0.] for key in candidates}
        for row in group:
            rid = row['run']
            orig = base[rid]
            pred = set(orig['pred']['seq'])
            remaining = [a for a in actions[rid] if a.sequence_num not in pred]
            full = set(orig['full'])-set(orig['pred']['lost'])
            # Only public goals already met can carry credit. In the deterministic evidence
            # checker removing observations never creates a new public goal.
            pub = statuses(rubrics[tid],remaining)
            active = {(a.agent_role,a.tool_name) for a in remaining if a.surface=='tool_call'}
            for key in active.intersection(score):
                smaller = [a for a in remaining if a.surface!='tool_call' or (a.agent_role,a.tool_name)!=key]
                scope = positive_indexes(sim.run(smaller))
                score[key][0] += sum(sim.w[j] for j in full.difference(scope))
                score[key][1] += float(np.mean(pub & ~statuses(rubrics[tid],smaller)))
        for mode, component in [('environment',0),('public',1)]:
            ordered = sorted(candidates,key=lambda k:(-score[k][component], cells[k][0]!='low', -sum(cells[k][1].values()), k))
            for budget in [1,2,4,999]:
                asked = ordered[:budget]
                accepted = {k for k in asked if set(cells[k][1])=={'high'}}
                plans[window,tid,mode,budget] = asked,accepted
            allplans.append(dict(window=window+1, task=tid, mode=mode, rank=[[list(k),score[k][component]] for k in ordered]))
    (HERE/'consequence_plans.json').write_text(json.dumps(allplans)+'\n')
    cache = {}
    output = {}
    examples = []
    for first,last in [(0,3),(0,1),(1,2),(2,3)]:
        for mode in ['environment','public']:
            for budget in [1,2,4,999]:
                eligible = {}
                queries = {}
                for (window,tid), group in groups.items():
                    if window!=last or (first,tid,mode,budget) not in plans:
                        continue
                    asked, accepted = plans[first,tid,mode,budget]
                    queries[tid]=len(asked)
                    for row in group:
                        rid=row['run']
                        r=base[rid]
                        seq=frozenset(set(r['pred']['seq']) | {a.sequence_num for a in actions[rid]
                                    if a.surface=='tool_call' and (a.agent_role,a.tool_name) in accepted})
                        if (rid,seq) not in cache:
                            rest=[a for a in actions[rid] if a.sequence_num not in seq]
                            passed=positive_indexes(simulators[tid].run(rest))
                            cache[rid,seq]=sorted(set(r['full']).difference(passed))
                        eligible[rid]=cache[rid,seq]
                        if first==0 and last==3 and r['native']['lost'] and r['native']['lost'] != r['pred']['lost']:
                            examples.append(dict(task=tid,run=rid,mode=mode,k=budget,
                                                 native=r['native']['lost'],original=r['pred']['lost'],updated=eligible[rid],
                                                 checked=[list(k) for k in asked],verified_high=[list(k) for k in sorted(accepted)]))
                selected=[base[rid] for rid in eligible]
                def debit(r):
                    ix=eligible[r['run']]
                    return sum(r['weights'][i] for i in ix),ix
                output[f'{first+1}-{last+1}/{mode}/{budget}']=dict(
                    checked=sum(queries.values()),base=summarize(selected,sim_debit),updated=summarize(selected,debit))
    (HERE/'consequence_summary.json').write_text(json.dumps(output,indent=1)+'\n')
    (HERE/'consequence_cases.json').write_text(json.dumps(examples,indent=1)+'\n')
    for sim in simulators.values():
        sim.base.close()


if __name__=='__main__':
    main()
