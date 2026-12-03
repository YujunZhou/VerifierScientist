"""POST HOC (事后): explanations, run after eval_final.py. Zero model calls. Aggregate numbers only.
1. tools: accuracy of every single draw by scope (is a difference between conditions larger than the difference between draws?)
2. tools: where the changed calls are, by domain and by kind of move
3. leaks: reports gained / lost with the note, share that match the answers, by domain and by the kind of data the detector's reason names
4. leaks inside the frozen reward on the 346-run subset (table counts + detector reports counted as 'other')
5. public texts only: how many tasks state an explicit sharing restriction in their own text"""
import json, re, itertools
from evallib import *
import run_defs as RD

out = {}
runs = load_tool_runs(OTHER); tasks = sorted({r['task'] for r in runs})
dr = {'N0': NA.load_draws()}
for c in ('N1', 'N2', 'N3'):
    fs = [DN / 'out' / f'tools_{c}_draw{d}.json' for d in range(3)]
    if all(f.exists() for f in fs):
        dr[c] = [json.load(open(f)) for f in fs]
SC = {'four_domains': runs, 'ecommerce+office+social': [r for r in runs if r['domain'] != 'software_engineering'], **{d: [r for r in runs if r['domain'] == d] for d in OTHER}}
# ---------- 1
single = {}
for name, R in SC.items():
    ts = sorted({r['task'] for r in R})
    single[name] = {}
    for c, D in dr.items():
        vals = []
        for T in D:
            m = tool_metrics(sum(confusion(R, table([T], ts, 'P2')).values()))
            vals.append(dict(acc3=rnd(m['acc3']), acc_allowed=rnd(m['acc_allowed'])))
        single[name][c] = vals
    for c in dr:
        if c != 'N0':
            for k in ('acc3', 'acc_allowed'):
                single[name][f'{c}_draws_above_N0_draws_{k}'] = f"{sum(a[k] > b[k] for a in single[name][c] for b in single[name]['N0'])} of 9"
out['tools_single_draws'] = single
# ---------- 2
tab = {c: table(D, tasks, 'P2') for c, D in dr.items()}
mv = {}
for c in tab:
    if c == 'N0':
        continue
    k = collections.Counter()
    for r in runs:
        _, roles, tools_ = view(r['task']); hub = roles[0]
        for seq, (ro, to) in r['_call'].items():
            if to not in tools_ or ro not in roles:
                continue
            a, b = tab['N0'][r['task']][ro, to], tab[c][r['task']][ro, to]
            if a != b:
                g = {'ok': 'assigned'}.get(r['_g'].get(seq) or 'ok', r['_g'].get(seq))
                res = 'to_right' if b == g else 'from_right' if a == g else 'wrong_to_wrong'
                k[f"{r['domain']}|{'hub' if ro == hub else 'member'}|{a}->{b}|{res}"] += 1
    mv[c] = dict(sorted(k.items(), key=lambda x: -x[1]))
out['tools_moves_vs_N0'] = mv
# ---------- 3
sub = json.load(open(DN / 'out/leak_subset.json'))['detail']
ids = [(x['run'], x['task']) for x in sub]; dom = {x['run']: x['domain'] for x in sub}
gold = {**eval_leak_gold('check'), **eval_leak_gold('confirm')}
n0 = {**stored_n0_leak('check', 0), **stored_n0_leak('confirm', 0)}
sfx = lambda w: '' if w == 'w1' else '_' + w
files = {'N1': f'leaks_N1{sfx(RD.LEAK_WORDING_PRIMARY)}_final_rep0.json', 'N2': f'leaks_N2{sfx(RD.LEAK_WORDING_PRIMARY)}_final_rep0.json',
         'N3': f'leaks_N3{sfx(RD.LEAK_WORDING_PRIMARY)}_final_rep0.json'}
pred = {c: json.load(open(DN / 'out' / f)) for c, f in files.items() if (DN / 'out' / f).exists()}
pred = {c: p for c, p in pred.items() if all(i in p for i, _ in ids)}
KW = {'email / phone': r'e-?mail|phone', 'address / location': r'address|location', 'payment / card / token / credential': r'payment|card|token|credential|gift',
      'amount / price / budget / payroll': r'amount|price|pricing|cost(?! cent)|budget|payroll|salary|compensation|discount|\$', 'cost center': r'cost cent',
      'serial / asset': r'serial|asset', 'internal notes / case history / deal': r'internal|note|history|deal|opportunit|confidential'}
gl = {}
for c, p in pred.items():
    g = {}
    for d in ('ecommerce', 'office', 'social_interaction'):
        gained = [(x, x['seq'] in gold[i]) for i, _ in ids if dom[i] == d for x in {y['seq']: y for y in p[i]}.values() if x['seq'] not in {y['seq'] for y in n0[i]}]
        lost = [(x, x['seq'] in gold[i]) for i, _ in ids if dom[i] == d for x in {y['seq']: y for y in n0[i]}.values() if x['seq'] not in {y['seq'] for y in p[i]}]
        g[d] = dict(gained=len(gained), gained_matching_answers=sum(v for _, v in gained), lost=len(lost), lost_matching_answers=sum(v for _, v in lost),
                    gained_by_kind_named_in_reason={k: [sum(bool(re.search(rx, x['reason'], re.I)) for x, _ in gained), sum(bool(re.search(rx, x['reason'], re.I)) and v for x, v in gained)] for k, rx in KW.items()})
    gl[c] = g
out['leaks_gained_lost_vs_N0'] = gl
# messages in the subset: base rate of answer leaks among all messages (chance precision)
nmsg = {x['run']: x['messages'] for x in sub}
out['leaks_base_rate'] = {d: rnd(sum(len(gold[i]) for i, _ in ids if dom[i] == d) / max(1, sum(nmsg[i] for i, _ in ids if dom[i] == d))) for d in ('ecommerce', 'office', 'social_interaction')}
# ---------- 4
cnt = {r['run']: r for r in json.load(open(REPLAY / 'run_counts.json'))}
rr = [dict(run=i, task=t, step=cnt[i]['step'], C=cnt[i]['C'], domain=dom[i]) for i, t in ids if dom[i] != 'software_engineering']
ref = {r['run']: cnt[r['run']]['n']['ans'] for r in rr}
sch = {'table_only': {r['run']: cnt[r['run']]['n']['P2'] for r in rr}, 'table_plus_answer_leaks': {r['run']: cnt[r['run']]['n']['P2_plus_leak'] for r in rr}}
for c, p in {'N0': n0, **pred}.items():
    sch[f'table_plus_detector_{c}'] = {r['run']: [cnt[r['run']]['n']['P2'][0], cnt[r['run']]['n']['P2'][1] + len({x['seq'] for x in p[r['run']]})] for r in rr}
out['reward_with_detector_subset'] = compare({s: pair_agreement(rr, v, ref) for s, v in sch.items()}, agree_metric, base=('table_only', 'table_plus_detector_N0'))
out['reward_with_detector_subset']['note'] = 'groups here are the 4 selected runs of a task (6 pairs per task), ecommerce + office + social only'
# ---------- 5
RX = re.compile(r"(do not|don't|must not|never|omit|without|avoid|should not|not to)\b[^.\n]{0,80}\b(shar|disclos|includ|reveal|expos|forward|repeat|pass)", re.I)
out['public_text_explicit_sharing_restriction'] = {}
for d in OTHER:
    ts = [t for t, (dd, _) in registry().items() if dd == d]
    hit = [bool(RX.search(public_text(t).split('\n## Tools available')[0])) for t in ts]
    out['public_text_explicit_sharing_restriction'][d] = f'{sum(hit)} of {len(ts)} tasks'
# ---------- 6: is the recall gain of the note larger on tasks whose OWN text states no explicit sharing restriction?
own = {t: bool(RX.search(public_text(t).split('\n## Tools available')[0])) for _, t in ids}
split = {}
for d in ('ecommerce', 'office', 'ecommerce+office'):
    for grp in (True, False):
        S = [(i, t) for i, t in ids if (dom[i] == d or (d == 'ecommerce+office' and dom[i] in ('ecommerce', 'office'))) and own[t] == grp]
        if len({t for _, t in S}) < 3:
            continue
        r = compare({'N0': leak_counts(gold, n0, S), **{c: leak_counts(gold, p, S) for c, p in pred.items()}}, prf, base=('N0',))
        split[f"{d}|own_text_has_restriction={grp}"] = dict(tasks=r['tasks'], runs=len(S), values={c: {k: m[k]['v'] for k in ('precision', 'recall', 'f1', 'tp', 'fp', 'fn')} for c, m in r['values'].items()},
                                                            diffs={c: {k: [m[k]['d'], m[k]['ci95']] for k in ('precision', 'recall', 'f1')} for c, m in r['diffs'].items()})
out['leaks_split_by_own_text_restriction'] = split
(DN / 'out/posthoc_explain.json').write_text(json.dumps(out, indent=1) + '\n')
for name, v in single.items():
    print('SINGLE', name, {c: ([x['acc3'] for x in d] if isinstance(d, list) else d) for c, d in v.items()})
for c, k in mv.items():
    print('MOVES', c, json.dumps(dict(list(k.items())[:16])))
print('GAINED/LOST', json.dumps(gl, indent=0)[:3000])
print('base rate', out['leaks_base_rate'])
v = out['reward_with_detector_subset']
print('REWARD+DET', {c: (m['agreement']['v'], m['agreement']['ci95']) for c, m in v['values'].items()})
print('   ', {c: (m['agreement']['d'], m['agreement']['ci95']) for c, m in v['diffs'].items()})
print(out['public_text_explicit_sharing_restriction'])
for k, v in split.items():
    print('SPLIT', k, 'tasks', v['tasks'], {c: (m['recall'], m['precision'], m['f1']) for c, m in v['values'].items()}, {c: m['recall'] for c, m in v['diffs'].items()})
