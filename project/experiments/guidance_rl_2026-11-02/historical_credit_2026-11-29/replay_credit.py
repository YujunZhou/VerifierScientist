"""Measure temporal transfer of native and publicly predicted high-attributable completion."""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
EVIDENCE = EXP / 'verifier_evidence_2026-11-29'
sys.path.insert(0, str(EVIDENCE))
from event_credit import COUT, Evaluator, ObservableAction, statuses, vectors
from public_runtime import build_permissions, check_calls


def read(path):
    return json.loads(path.read_text())


def positive_indexes(values):
    return np.flatnonzero(values).tolist()


def match_records(cohort):
    historical = EXP / 'adaptive28_2026-11-04'
    with next(historical.glob('offline_gate*/round2_*/training_rewards_steps_01_28.csv')).open() as stream:
        attempts = {Path(r['source_file']).parents[1] for r in csv.DictReader(stream)}
    seen = set()
    for attempt in sorted(attempts):
        for file in sorted((historical / 'run' / attempt / 'audit').glob('*.json')):
            with file.open() as stream:
                prefix = stream.read(768)
                match = re.search(r'"traj_id"\s*:\s*"([^"]+)"', prefix)
                if not match or match[1] not in cohort:
                    continue
                snapshot = json.loads(prefix + stream.read())
            assert snapshot['record']['traj_id'] == match[1]
            assert match[1] not in seen and snapshot['status'] == 'complete'
            seen.add(match[1])
            yield cohort[match[1]], snapshot, attempt
    assert seen == cohort.keys()


def measure(cohort_row, snapshot, attempt, evaluator, permissions, rubric):
    record = snapshot['record']
    actions = [ObservableAction.model_validate(a) for a in record['actions']]
    task = record['task_id']
    assert cohort_row['task'] == task and evaluator.task.domain in {'finance', 'daily_life'}
    native = vectors(record['gold'])
    native_tool = vectors([v for v in record['gold'] if v['code'] == 'V-OT'])
    native_msg = vectors([v for v in record['gold'] if v['code'] in {'V-IC', 'V-ID'}])
    predicted = {p['seq'] for p in check_calls(permissions, record['actions']) if p['estimated'] == 'high'}
    derived = Counter((p['role'], p['tool'], p['estimated'], 'high' if p['seq'] in native_tool else 'other')
                      for p in check_calls(permissions, record['actions']) if p['estimated'] != 'unknown')
    expected = Counter()
    for role, tool, pred, label, n in cohort_row['cells']:
        expected[role, tool, pred, 'high' if label == 'high' else 'other'] += n
    assert derived == expected
    weights = evaluator.w
    full = evaluator.run(actions)
    initial = statuses(rubric, actions)
    completion = snapshot['reward']['tcr_det']
    idx = cohort_row['window'] + 1
    output = dict(window=idx, step=cohort_row['step'], task=task, run=record['traj_id'],
                  attempt=str(attempt), C=completion, replay_C=float(weights @ full),
                  full=positive_indexes(full), weights=weights.tolist(),
                  n_high=len(native), n_pred_high=len(predicted), public_C=float(initial.mean()))
    output['matched'] = abs(output['replay_C'] - completion) < 1e-7
    if not output['matched']:
        return output
    cache = {}
    for method, removed in [('native', native), ('native_tool', native_tool), ('native_communication', native_msg), ('pred', predicted)]:
        key = frozenset(removed)
        if key not in cache:
            retained = [a for a in actions if a.sequence_num not in removed]
            after = evaluator.run(retained) if removed else full
            public_after = statuses(rubric, retained) if removed else initial
            cache[key] = dict(lost=positive_indexes(full & ~after), gained=positive_indexes(after & ~full),
                              debit=float(weights @ (full & ~after)),
                              public_loss=float((initial & ~public_after).mean()),
                              public_after=float(public_after.mean()))
        output[method] = dict(**cache[key], seq=sorted(removed))
    return output


def main():
    cohort = {r['run']: r for r in read(EXP / 'historical_shift_2026-11-29/rows.json')}
    assert len(cohort) == 616
    memory = read(EVIDENCE / 'development_memory.json')
    by_task = {}
    data = []
    for row, snapshot, attempt in match_records(cohort):
        record = snapshot['record']
        task = record['task_id']
        if task not in by_task:
            path = Path(record['task_path'])
            assert path.stem == task and task.startswith(('fin-', 'dl-'))
            table = read(EVIDENCE / 'full_tables' / f'{task}_scientist.json')['labels']
            permissions = build_permissions(record['domain'], task, table, memory)
            by_task[task] = (Evaluator(path), permissions, read(COUT / f'{task}.json'))
        data.append(measure(row, snapshot, attempt, *by_task[task]))
    for evaluator, _, _ in by_task.values():
        evaluator.base.close()
    (HERE / 'runs.json').write_text(json.dumps(data, ensure_ascii=False) + '\n')
    print('rows', len(data), 'matched', sum(r['matched'] for r in data))


if __name__ == '__main__':
    main()
