"""Audit earlier selected cells once and evaluate downstream credit on later same-task traces."""
from collections import defaultdict
from replay_credit import HERE, EXP, EVIDENCE, Evaluator, ObservableAction, read, match_records, positive_indexes, json, sys
from pathlib import Path

sys.path.insert(0, str(EXP/'historical_shift_2026-11-29'))
from review_transfer import summarize_cells


def main():
    cohort = {r['run']: r for r in read(EXP/'historical_shift_2026-11-29/rows.json')}
    base = {r['run']: r for r in read(HERE/'runs.json')}
    groups = defaultdict(list)
    for r in cohort.values():
        groups[r['window'],r['task']].append(r)
    plans = {}
    for (window, task), runs in groups.items():
        assert len(runs) == 8
        observed = summarize_cells(runs)
        candidates = [k for k in observed if observed[k][0] != 'high']
        ranks = sorted(candidates, key=lambda k: (observed[k][0] != 'low', -sum(observed[k][1].values()), k))
        for budget in (1,2,4):
            asked = ranks[:budget]
            plans[window,task,budget] = (asked, {k for k in asked if set(observed[k][1]) == {'high'}})
    prior_window = {1:[0],2:[1],3:[0,2]}
    simulators = {}
    records = []
    for row, snapshot, _ in match_records(cohort):
        window, task, rid = row['window'], row['task'], row['run']
        if window not in prior_window or not base[rid]['matched']:
            continue
        raw = snapshot['record']
        if task not in simulators:
            simulators[task] = Evaluator(Path(raw['task_path']))
        sim = simulators[task]
        acts = [ObservableAction.model_validate(a) for a in raw['actions']]
        full = set(base[rid]['full'])
        pred_seq = set(base[rid]['pred']['seq'])
        cache = {}
        for first in prior_window[window]:
            if (first,task) not in groups:
                continue
            for budget in (1,2,4):
                asked, accepted = plans[first,task,budget]
                seq = frozenset(pred_seq|{a.sequence_num for a in acts if a.surface=='tool_call' and (a.agent_role,a.tool_name) in accepted})
                if seq not in cache:
                    remaining = [a for a in acts if a.sequence_num not in seq]
                    passed = set(positive_indexes(sim.run(remaining)))
                    cache[seq] = sorted(full-passed)
                records.append(dict(first=first+1, last=window+1, task=task, run=rid, budget=budget,
                                    asked=asked, accepted=sorted(accepted), lost=cache[seq]))
    for sim in simulators.values():
        sim.base.close()
    (HERE/'review_runs.json').write_text(json.dumps(records)+'\n')


if __name__=='__main__':
    main()
