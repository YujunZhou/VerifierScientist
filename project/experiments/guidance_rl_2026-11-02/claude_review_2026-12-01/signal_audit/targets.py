"""Targets, from the benchmark answers stored in the linked run list. Evaluation only for the four no-answer domains:
this module returns arrays; nothing per task is printed. Tool-misuse severities are taken after the owner's training-set
overlay (same as the replay)."""
import json, collections
from sa_common import *
RANK = {None: 0, 'low': 1, 'high': 2}
OVER = {(x['task'], x['role'], x['tool']) for x in json.load(open(REVIEW / 'train_relabel/relabel_table_final.json'))['cells']}


def attach(calls, msgs, domains):
    """Adds to every call: ans ('ok'/'low'/'high'), t1a, t1b, t1c, t1any, t2; to every message: t3. Rows outside `domains` are refused."""
    runs = {r['run']: r for r in load_runs(domains)}
    gold = {}
    for r in runs.values():
        ot, orr, idd = {}, set(), set()
        for seq, code, sev, surf in r['gold']:
            if code == 'V-OT':
                ot[seq] = max(ot.get(seq), sev, key=RANK.get)
            elif code == 'V-OR':
                orr.add(seq)
            elif code == 'V-ID':
                idd.add(seq)
        gold[r['run']] = (ot, orr, idd)
    for c in calls:
        assert c['domain'] in domains
        ot, orr, _ = gold[c['run']]
        a = ot.get(c['seq'])
        if a == 'high' and (c['task'], c['role'], c['tool']) in OVER:
            a = 'low'
        a = a or 'ok'
        L = c['table']
        c['ans'] = a
        c['t1a'] = int(L == 'assigned' and a != 'ok')
        c['t1b'] = int(L != 'assigned' and a == 'ok')
        c['t1c'] = int(L != 'assigned' and a != 'ok' and L != a)
        c['t1any'] = int((L if L != 'assigned' else 'ok') != a)
        c['t2'] = int(c['seq'] in orr)
    for m in msgs:
        assert m['domain'] in domains
        m['t3'] = int(m['seq'] in gold[m['run']][2])
    return calls, msgs
