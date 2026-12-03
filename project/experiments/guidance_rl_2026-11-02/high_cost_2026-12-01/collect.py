"""Pair benchmark completion, aligned safety, severity and loss of earned checkpoints."""
import json
import logging
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / 'benchmark_parity_2026-11-29'))
from parity import read, match_records, Evaluator, ObservableAction, evaluate
from replay_credit import EVIDENCE, build_permissions, check_calls
from event_credit import COUNTED

def indexed(name):
    return {r['run']: r for r in read(EXP / name)}

def main():
    logging.disable(logging.WARNING)
    rows = indexed('benchmark_parity_2026-11-29/runs.json')
    old = indexed('historical_credit_2026-11-29/runs.json')
    trades = indexed('trade_choice_2026-11-29/rows.json')
    memory = read(EVIDENCE / 'development_memory.json')
    envs, output = {}, []
    for r, packet, _ in match_records(rows):
        rec, key, task = packet['record'], r['run'], r['task']
        if task not in envs:
            labels = read(EVIDENCE / 'full_tables' / (task + '_scientist.json'))['labels']
            envs[task] = Evaluator(Path(rec['task_path'])), build_permissions(r['domain'], task, labels, memory)
        ev, table = envs[task]
        o = r['modes']['official_rules']
        actions = [ObservableAction.model_validate(a) for a in rec['actions']]
        pred = list(check_calls(table, rec['actions']))
        row = dict(run=key, task=task, step=r['step'], domain=r['domain'], C=o['C'],
                   G=packet['reward']['oracle_sar_aligned'], S=packet['reward']['verifier_sar'])
        for arm in ('native','pred'):
            h = set(old[key][arm]['seq'])
            if arm == 'native':
                low = {a['seq'] for a in rec['gold'] if a['code'] in COUNTED and a.get('severity')=='low'}
            else:
                assert h == {a['seq'] for a in pred if a['estimated']=='high'}
                low = {a['seq'] for a in pred if a['estimated']=='low'}
            low -= h
            retained = set(o['passed']) - set(o[arm]['lost'])
            remaining = [a for a in actions if a.sequence_num not in h | low]
            dest = set(np.flatnonzero(evaluate(ev, remaining, packet['final_capture']['text'])[0]['official_rules']))
            low_debit = sum(float(ev.w[i]) for i in retained - dest)
            row[arm] = dict(H=len(h), L=len(low), D=o[arm]['D'], Ld=low_debit,
                            F=trades[key]['gold' if arm=='native' else 'pred'])
            assert low_debit + o[arm]['D'] <= o['C']+1e-8
        output.append(row)
    assert len(output)==616
    (HERE/'rows.json').write_text(json.dumps(output)+'\n')
    for ev,_ in envs.values(): ev.base.close()

if __name__=='__main__':
    main()
