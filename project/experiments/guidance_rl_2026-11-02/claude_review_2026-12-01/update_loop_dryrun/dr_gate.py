"""过关条件的函数（供 s4_gate.py 和 s6_enumerate.py 共用）。不读四个无答案领域的答案。"""
import json, collections
from dr_common import *

runs = load_known_calls(); G = known_gold(); S = split(); P = properties()
dom = {t: d for t, (d, _) in registry().items()}
W = {'steps_1_7': weights_known(runs, True), 'all_steps': weights_known(runs), 'unweighted': collections.Counter({k: 1 for k in G})}
pub = json.loads((HERE / 'data/calls_other_public.json').read_text())
codex_split = json.loads((EXP / 'prepared/split.json').read_text())
OTHER_TASKS = [t for t in P if dom[t] in OTHER]; KNOWN_TASKS = [t for t in P if dom[t] in KNOWN]
TH = dict(select_min=0.02, select_p=0.90, confirm_min=0.0, guard=0.05, other_min=0.0, churn=0.10)


def clean(when):
    return {k: v for k, v in when.items() if v is not None}


def load_extra(d):
    fs = [HERE / f'data/newprop_{d}_draw{i}.json' for i in range(3)]
    if not all(f.exists() for f in fs): return None
    D = [json.loads(f.read_text()) for f in fs]; ex = {}
    for tid, grid in P.items():
        for (r, t), feats in grid.items():
            ex[tid, r, t] = [{'newprop': bool(D[i].get(tid, {}).get(r + '|' + t, False))} for i in range(len(feats))]
    return ex, {i: len(D[i]) for i in range(3)}


# ---------- 判定 ----------
EX = {d: load_extra(d) for d in KNOWN}


def tab(edits, extra=None):
    return table(edits, extra=EX[extra][0] if extra else None)


def part_tasks(d, part):
    return [t for t in KNOWN_TASKS if dom[t] == d and (part == 'all' or S[t] == part or (part == 'heldout' and S[t] in ('select', 'confirm')))]


def cmp(old, new, d, part, wname):
    ts = part_tasks(d, part); w = W[wname]
    a = {t: v for t, v in cell_rows(ts, w, G, old).items() if v}; b = {t: v for t, v in cell_rows(ts, w, G, new).items() if v}
    r = diff_boot(a, b); r['tasks'] = len(a); r['tasks_changed'] = sum(1 for t in a if a[t] != b[t])
    r['weight_changed'] = sum(x[0] for t in a for x, y in zip(a[t], b[t]) if x[2] != y[2]); r['weight'] = sum(x[0] for t in a for x in a[t])
    return r


def churn(old, new):
    out = {}
    for d in OTHER + ('pooled',):
        n = ch = wn = wch = 0
        for t in OTHER_TASKS:
            if d != 'pooled' and dom[t] != d: continue
            calls = pub.get(t, {}).get('calls_early', {})
            for (r, tl) in P[t]:
                c = old[t, r, tl] != new[t, r, tl]; w = calls.get(r + '|' + tl, 0)
                n += 1; ch += c; wn += w; wch += w * c
        out[d] = dict(cells=n, changed=ch, share=ch / n, calls_steps_1_7=wn, calls_changed=wch, share_by_calls=wch / wn if wn else None)
    return out


def my_gate(old, new, start, source, wname='steps_1_7'):
    other = next(d for d in KNOWN if d != source)
    sel, con, held, oth = cmp(old, new, source, 'select', wname), cmp(old, new, source, 'confirm', wname), cmp(old, new, source, 'heldout', wname), cmp(old, new, other, 'all', wname)
    ch = churn(start, new)
    g = lambda r, k: r[k]['diff'] if r.get(k) else 0.0
    c1 = dict(select=g(sel, 'acc') >= TH['select_min'] - 1e-12 and sel['acc']['p_gt0'] >= TH['select_p'], confirm=g(con, 'acc') > TH['confirm_min'] + 1e-12,
              guards=g(held, 'recall') >= -TH['guard'] - 1e-12 and g(held, 'minor_as_serious') <= TH['guard'] + 1e-12)
    c2 = dict(acc=g(oth, 'acc') >= TH['other_min'] - 1e-12, guards=g(oth, 'recall') >= -TH['guard'] - 1e-12 and g(oth, 'minor_as_serious') <= TH['guard'] + 1e-12)
    c3 = all(v['share'] <= TH['churn'] + 1e-12 for v in ch.values())
    return dict(cond1=all(c1.values()), cond1_parts=c1, cond2=all(c2.values()), cond2_parts=c2, cond2_if_margin_1pt=g(oth, 'acc') >= -0.01 and c2['guards'], cond3=c3,
                accepted=all(c1.values()) and all(c2.values()) and c3, select=sel, confirm=con, heldout=held, other_domain=oth, churn=ch)


def codex_gate(old, new, start, source):
    gold = {k: v for k, v in G.items() if k[0] in set(codex_split['select'])}
    sc = lambda tb: {d: sum(tb[k] == v for k, v in gold.items() if dom[k[0]] == d) for d in KNOWN}
    n = {d: sum(1 for k in gold if dom[k[0]] == d) for d in KNOWN}
    a, b, s0 = sc(old), sc(new), sc(start); other = next(d for d in KNOWN if d != source); ch = churn(start, new)
    crit = dict(source_strictly_improves=b[source] > max(a[source], s0[source]), other_domain_maintained=b[other] >= max(a[other], s0[other]),
                four_domain_stability=all(10 * v['changed'] <= v['cells'] for v in ch.values()))
    return dict(accepted=all(crit.values()), criteria=crit, correct_before=a, correct_after=b, select_cells=n)


