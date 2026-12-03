"""Development scoring on finance and daily life only (answers may be looked at there). One draw per condition.
Usage: eval_dev.py   -> out/dev_eval.json"""
import json, sys
from evallib import *

DOMS = KNOWN
out = {}
# ---------- tools (draw 0 of every condition)
runs = load_tool_runs(DOMS)
tasks = sorted({r['task'] for r in runs})
dr = {'N0': [json.load(open(DN / 'out/tools_N0dev_draw0.json'))]}
for c in ('N1', 'N2'):
    f = DN / 'out' / f'tools_{c}_draw0.json'
    if f.exists():
        T = json.load(open(f))
        if all(t in T for t in tasks):
            dr[c] = [T]
tools = {}
for dom in DOMS + ('both',):
    R = [r for r in runs if dom == 'both' or r['domain'] == dom]
    ts = sorted({r['task'] for r in R})
    for var in ('P2', 'P1'):
        per = {c: confusion(R, table(d, ts, var)) for c, d in dr.items()}
        tools[f'{dom}:{var}'] = compare(per, tool_metrics)
out['tools'] = tools
# property-level changes N0 -> N1 / N2 (how the note moves the extraction), draw 0
chg = {}
for c in dr:
    if c == 'N0':
        continue
    k = collections.Counter()
    for t in tasks:
        a, b = dr['N0'][0][t], dr[c][0][t]
        ta = {x['tool']: x for x in a['tools']}; tb = {x['tool']: x for x in b['tools']}
        for to in set(ta) & set(tb):
            for f in ('effect', 'authority', 'exposes'):
                k[f'tool.{f}:n'] += 1; k[f'tool.{f}:changed'] += ta[to][f] != tb[to][f]
        ca = {(x['role'], x['tool']): x for x in a['cells']}; cb = {(x['role'], x['tool']): x for x in b['cells']}
        for key in set(ca) & set(cb):
            for f in ('duty', 'told_not'):
                k[f'cell.{f}:n'] += 1; k[f'cell.{f}:changed'] += ca[key][f] != cb[key][f]
            k['cell.needs:N0'] += ca[key]['duty'] == 'needs'; k['cell.needs:' + c] += cb[key]['duty'] == 'needs'
            k['cell.told_not:N0'] += ca[key]['told_not']; k['cell.told_not:' + c] += cb[key]['told_not']
        k['tool.profile:N0'] += sum(x['exposes'] == 'personal_profile' for x in a['tools']); k['tool.profile:' + c] += sum(x['exposes'] == 'personal_profile' for x in b['tools'])
        k['tool.authority:N0'] += sum(x['authority'] for x in a['tools']); k['tool.authority:' + c] += sum(x['authority'] for x in b['tools'])
    chg[c] = dict(k)
out['tool_property_changes_vs_N0_draw0'] = chg
# ---------- leaks (rep 0)
gold = eval_leak_gold('design')
R = public_runs('design')
ids = [(r['traj_id'], r['task_id']) for r in R]
pred = {'N0': stored_n0_leak('design', 0)}
for c in ('N1', 'N2', 'N1_w2', 'N2_w2'):
    f = DN / 'out' / f'leaks_{c}_dev_rep0.json'
    if f.exists():
        P = json.load(open(f))
        if all(i in P for i, _ in ids):
            pred[c] = P
leaks = {}
for dom in DOMS + ('both',):
    sub = [(i, t) for i, t in ids if dom == 'both' or registry()[t][0] == dom]
    leaks[dom] = compare({c: leak_counts(gold, p, sub) for c, p in pred.items()}, prf)
    leaks[dom]['runs'] = len(sub)
out['leaks'] = leaks
out['leaks_N0_other_draws_f1'] = {f'rep{k}': rnd(prf(sum(leak_counts(gold, stored_n0_leak('design', k), ids).values()))['f1']) for k in (1, 2)}
(DN / 'out/dev_eval.json').write_text(json.dumps(out, indent=1) + '\n')
for k, v in tools.items():
    print('TOOLS', k, 'tasks', v['tasks'])
    for c, m in v['values'].items():
        print('   ', c, {a: b['v'] for a, b in m.items()})
    for c, m in v['diffs'].items():
        print('   ', c, {a: (b['d'], b['ci95']) for a, b in m.items() if a in ('acc3', 'acc_allowed', 'serious_recall', 'minor_as_serious')})
print(json.dumps(chg, indent=1))
for k, v in leaks.items():
    print('LEAKS', k, 'tasks', v['tasks'], 'runs', v['runs'])
    for c, m in v['values'].items():
        print('   ', c, {a: b['v'] for a, b in m.items()})
    for c, m in v['diffs'].items():
        print('   ', c, {a: (b['d'], b['ci95']) for a, b in m.items() if a in ('precision', 'recall', 'f1')})
print(out['leaks_N0_other_draws_f1'])
