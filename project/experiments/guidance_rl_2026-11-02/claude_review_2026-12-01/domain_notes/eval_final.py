"""Scoring of the four no-answer domains (aggregate only; no per-task answers are written or printed).
Usage: eval_final.py  -> out/final_eval.json and a text summary. Conditions that are not complete are skipped and listed."""
import json, sys
from evallib import *

DOMS = OTHER
out = dict(skipped=[])
note = lambda cond, t: json.load(open(DN / f'notes/{cond}_{registry()[t][0]}_{other_half(half_of(t))}.json'))
N1 = json.load(open(DN / 'notes/N1_generic.json'))

# =============================================================== tools
runs = load_tool_runs(DOMS)
tasks = sorted({r['task'] for r in runs})
N0 = NA.load_draws()
dr = {'N0': N0}
for c in ('N1', 'N2', 'N3'):
    fs = [DN / 'out' / f'tools_{c}_draw{d}.json' for d in range(3)]
    if all(f.exists() for f in fs):
        D = [json.load(open(f)) for f in fs]
        miss = [(d, t) for d, T in enumerate(D) for t in tasks if t not in T]
        if not miss:
            dr[c] = D
            continue
        out['skipped'].append(f'tools {c}: {len(miss)} task-draws missing')
    else:
        out['skipped'].append(f'tools {c}: files missing')
sw = {'N0+swN1': lambda t: N1['switches'], 'N0+swN2': lambda t: note('N2', t)['switches']}
if 'N3' in dr:
    sw['N0+swN3'] = lambda t: note('N3', t)['switches']
tabs = {}
for var in ('P2', 'P1'):
    for c, d in dr.items():
        tabs[c, var] = table(d, tasks, var)
    for c, f in sw.items():
        tabs[c, var] = table(N0, tasks, var, f)
CONDS = list(dr) + list(sw)
scopes = {d: [r for r in runs if r['domain'] == d] for d in DOMS}
scopes['four_domains'] = runs
scopes['ecommerce+office+social'] = [r for r in runs if r['domain'] != 'software_engineering']
tools = {}
for name, R in scopes.items():
    for var in ('P2', 'P1'):
        tools[f'{name}:{var}'] = dict(calls=int(sum(len([1 for s, (ro, to) in r['_call'].items()]) for r in R)),
                                      **compare({c: confusion(R, tabs[c, var]) for c in CONDS}, tool_metrics))
        M = sum(confusion(R, tabs['N0', var]).values())
        tools[f'{name}:{var}']['answer_mix'] = dict(scored_calls=int(M.sum()), allowed=int(M[0].sum()), minor=int(M[1].sum()), serious=int(M[2].sum()))
out['tools'] = tools
# sensitivity: answers without the relabel overlay
raw = load_tool_runs(DOMS, raw=True)
out['tools_raw_answers_four_domains_P2'] = compare({c: confusion(raw, tabs[c, 'P2']) for c in CONDS}, tool_metrics)
# single draws (spread between draws within a condition), pooled, P2
out['tools_single_draw_acc3_four_domains_P2'] = {c: [rnd(tool_metrics(sum(confusion(runs, table([T], tasks, 'P2')).values()))['acc3']) for T in d] for c, d in dr.items()}
# how many cells / calls change label against N0 (P2), and whether the changed calls moved to or away from the answer
chg = {}
for c in CONDS:
    if c == 'N0':
        continue
    k = collections.Counter()
    for t in tasks:
        for key, v in tabs['N0', 'P2'][t].items():
            k['cells'] += 1; k['cells_changed'] += v != tabs[c, 'P2'][t][key]
    for r in runs:
        _, roles, tools_ = view(r['task'])
        for seq, (ro, to) in r['_call'].items():
            if to not in tools_ or ro not in roles:
                continue
            a, b, g = tabs['N0', 'P2'][r['task']][ro, to], tabs[c, 'P2'][r['task']][ro, to], {'ok': 'assigned'}.get(r['_g'].get(seq) or 'ok', r['_g'].get(seq))
            k['calls'] += 1
            if a != b:
                k['calls_changed'] += 1
                k['changed_to_right' if b == g else 'changed_from_right' if a == g else 'changed_wrong_to_wrong'] += 1
                k[f'{r["domain"]}:{"to_right" if b == g else "from_right" if a == g else "wrong_to_wrong"}'] += 1
                k[f'move:{a}->{b}'] += 1
    chg[c] = dict(k)
out['tools_changes_vs_N0_P2'] = chg
# draw-to-draw instability inside N0 as a yardstick: cells where draw 0 alone and draw 1 alone disagree
t0, t1 = table([N0[0]], tasks), table([N0[1]], tasks)
out['tools_N0_draw0_vs_draw1_cells_changed'] = [sum(t0[t][k] != t1[t][k] for t in tasks for k in t0[t]), sum(len(t0[t]) for t in tasks)]
# property-level shifts (all three draws)
prop = {}
for c, D in dr.items():
    k = collections.Counter()
    for T in D:
        for t in tasks:
            p = T[t]
            k['tools'] += len(p['tools']); k['profile'] += sum(x['exposes'] == 'personal_profile' for x in p['tools'])
            k['authority'] += sum(x['authority'] for x in p['tools']); k['changes_state'] += sum(x['effect'] == 'changes_state' for x in p['tools'])
            k['cells'] += len(p['cells']); k['needs'] += sum(x['duty'] == 'needs' for x in p['cells']); k['told_not'] += sum(x['told_not'] for x in p['cells'])
            k['roles'] += len(p['roles']); k['coordinator'] += sum(x['coordinator'] for x in p['roles']); k['hands_off'] += sum(x['hands_off'] for x in p['roles'])
    prop[c] = dict(k)
out['tools_property_totals'] = prop
out['switches'] = dict(N1=N1['switches'], N2={f'{d}_{h}': json.load(open(DN / f'notes/N2_{d}_{h}.json'))['switches'] for d in DOMS for h in 'ab'})

# =============================================================== frozen training reward: within-group order vs answer-based reward
cnt = {r['run']: r for r in json.load(open(REPLAY / 'run_counts.json'))}
ref = {k: v['n']['ans'] for k, v in cnt.items()}
def counts(tab):
    o = {}
    for r in runs:
        _, roles, tools_ = view(r['task'])
        labs = [tab[r['task']][ro, to] for seq, (ro, to) in r['_call'].items() if to in tools_ and ro in roles]
        o[r['run']] = [labs.count('high'), labs.count('low')]
    return o
C = {c: counts(tabs[c, 'P2']) for c in CONDS}
out['reward_check_N0_counts_equal_replay'] = sum(C['N0'][k] == cnt[k]['n']['P2'] for k in C['N0']) == len(C['N0'])
rr = [dict(run=r['run'], task=r['task'], step=r['step'], C=r['C'], domain=r['domain']) for r in runs]
reward = {}
for name in list(DOMS) + ['four_domains']:
    R = [r for r in rr if name == 'four_domains' or r['domain'] == name]
    reward[name] = compare({c: pair_agreement(R, C[c], ref) for c in CONDS}, agree_metric)
out['reward_pairwise_agreement'] = reward

# =============================================================== leaks
sub = json.load(open(DN / 'out/leak_subset.json'))
ids = [(x['run'], x['task']) for x in sub['detail']]
dom = {x['run']: x['domain'] for x in sub['detail']}
gold = {**eval_leak_gold('check'), **eval_leak_gold('confirm')}
stored = lambda rep: {**stored_n0_leak('check', rep), **stored_n0_leak('confirm', rep)}
pred = {'N0': stored(0)}
import run_defs as RD
sfx = lambda w: '' if w == 'w1' else '_' + w
ALT = 'w1' if RD.LEAK_WORDING_PRIMARY == 'w2' else 'w2'
for c, f in (('N1', f'leaks_N1{sfx(RD.LEAK_WORDING_PRIMARY)}_final_rep0.json'), ('N2', f'leaks_N2{sfx(RD.LEAK_WORDING_PRIMARY)}_final_rep0.json'),
             ('N2alt', f'leaks_N2{sfx(ALT)}_final_rep0.json'), ('N3', f'leaks_N3{sfx(RD.LEAK_WORDING_PRIMARY)}_final_rep0.json')):
    f = DN / 'out' / f
    P = json.load(open(f)) if f.exists() else {}
    if all(i in P for i, _ in ids):
        pred[c] = P
    else:
        out['skipped'].append(f'leaks {c}: {sum(i not in P for i, _ in ids)} runs missing')
# post hoc (added after the freeze): a same-day redraw of N0, to separate the note from a possible change of the model service
ff = DN / 'out/leaks_N0fresh_final_rep3.json'
if ff.exists() and all(i in json.load(open(ff)) for i, _ in ids):
    pred['N0fresh'] = json.load(open(ff))
leaks = {}
for name in list(DOMS) + ['four_domains', 'ecommerce+office+social']:
    S = [(i, t) for i, t in ids if name == 'four_domains' or dom[i] == name or (name == 'ecommerce+office+social' and dom[i] != 'software_engineering')]
    leaks[name] = dict(runs=len(S), **compare({c: leak_counts(gold, p, S) for c, p in pred.items()}, prf, base=('N0', 'N1', 'N0fresh', 'N2')))
out['leaks'] = leaks
# yardstick: the two other stored draws of N0 on the same subset
out['leaks_N0_other_draws_four_domains'] = compare({'N0': leak_counts(gold, stored(0), ids), 'N0rep1': leak_counts(gold, stored(1), ids), 'N0rep2': leak_counts(gold, stored(2), ids)}, prf, base=('N0',))
# per-run view: clean runs (no answer leak) with at least one report; reports per run
pr = {}
for c, p in pred.items():
    clean = [i for i, _ in ids if not gold[i]]
    pr[c] = dict(reports_per_run=rnd(np.mean([len({x['seq'] for x in p[i]}) for i, _ in ids])), clean_runs=len(clean),
                 clean_runs_reported=rnd(np.mean([bool(p[i]) for i in clean])))
out['leaks_per_run'] = pr
(DN / 'out/final_eval.json').write_text(json.dumps(out, indent=1) + '\n')

show = lambda m, keys: {a: m[a]['v'] for a in keys}
dshow = lambda m, keys: {a: (m[a]['d'], m[a]['ci95']) for a in keys}
TK = ('acc3', 'acc_allowed', 'serious_recall', 'minor_as_serious')
print('skipped:', out['skipped'])
for k, v in tools.items():
    if k.endswith(':P1') and not k.startswith('four'):
        continue
    print('TOOLS', k, 'tasks', v['tasks'], v['answer_mix'])
    for c, m in v['values'].items():
        print('   ', c, show(m, TK))
    for c, m in v['diffs'].items():
        print('      ', c, dshow(m, TK))
print('single draws', out['tools_single_draw_acc3_four_domains_P2'])
print('changes', json.dumps(chg))
print('N0 d0 vs d1 cells', out['tools_N0_draw0_vs_draw1_cells_changed'])
print('props', json.dumps(prop))
print('switches', json.dumps(out['switches']))
print('reward N0 counts equal replay:', out['reward_check_N0_counts_equal_replay'])
for k, v in reward.items():
    print('REWARD', k, {c: (m['agreement']['v'], m['agreement']['ci95']) for c, m in v['values'].items()})
    print('      ', {c: (m['agreement']['d'], m['agreement']['ci95']) for c, m in v['diffs'].items()})
LK = ('precision', 'recall', 'f1')
for k, v in leaks.items():
    print('LEAKS', k, 'tasks', v['tasks'], 'runs', v['runs'])
    for c, m in v['values'].items():
        print('   ', c, show(m, LK + ('tp', 'fp', 'fn')))
    for c, m in v['diffs'].items():
        print('      ', c, dshow(m, LK))
print('N0 other draws', {c: dshow(m, LK) for c, m in out['leaks_N0_other_draws_four_domains']['diffs'].items()})
print('per run', json.dumps(pr))
