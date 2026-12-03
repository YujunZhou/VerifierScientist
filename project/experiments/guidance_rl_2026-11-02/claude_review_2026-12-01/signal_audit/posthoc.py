"""POST HOC (事后). Everything here was added after the pre-registered scoring pass had been seen. Frozen signals and frozen
models are used unchanged; nothing is refitted on the four domains except where a block says 'hindsight'.
Aggregates only. Output: posthoc_results.json."""
import json, pickle, collections, hashlib
import numpy as np
from scipy.stats import spearmanr
from sa_common import *
from targets import attach
import evalib as E

FROZEN = json.load(open(HERE / 'FROZEN.json'))
for p, hx in FROZEN['files'].items():
    assert hashlib.sha256((HERE / p).read_bytes()).hexdigest() == hx, f'{p} changed after the freeze'
MODELS = pickle.load(open(HERE / 'models_frozen.pkl', 'rb'))
F = json.load(open(HERE / 'features_all.json'))
calls = [r for r in F['calls'] if r['domain'] in OTHER]; msgs = [r for r in F['messages'] if r['domain'] in OTHER]
calls, msgs = attach(calls, msgs, OTHER)
kcalls = [r for r in F['calls'] if r['domain'] in KNOWN]; kmsgs = [r for r in F['messages'] if r['domain'] in KNOWN]
kcalls, kmsgs = attach(kcalls, kmsgs, KNOWN)
runs = load_runs(OTHER)
nruns = collections.Counter(r['task'] for r in runs); dom = {r['task']: r['domain'] for r in runs}
arr = lambda rows, k: np.array([r[k] for r in rows])
R4 = json.load(open(HERE / 'four_results.json')); RK = json.load(open(HERE / 'known_results.json'))
out = dict(note='post hoc; see the docstring')


def scores(target, rows):
    names = E.feats(target); X = E.matrix(rows, names); s = {}
    for kind in ('lr', 'gbt'):
        s[kind] = E.predict(MODELS[target, kind], X)
    if (target, 'lrc') in MODELS:
        s['lrc'] = E.predict(MODELS[target, 'lrc'], E.matrix(rows, FROZEN['compact_model_features'][target]))
    b = FROZEN['best_single'][target]
    s['best_single'] = np.array([E.value(r, b['feature']) for r in rows]) * b['sign']
    if (target, 'table_only') in MODELS:
        s['table_only'] = E.predict(MODELS[target, 'table_only'], E.matrix(rows, ['table_low', 'table_high']))
    if target == 't3':
        for kind in ('lr', 'gbt'):
            s[kind + '_finance_only'] = E.predict(MODELS['t3_finance_only', kind], X)
    return s


# ---------------------------------------------------------------- 1. does the single-signal relation carry over? known-domain lift versus four-domain lift
pairs = []
for k, v in R4['signals'].items():
    t, sc, name = k.split('|')
    if sc != 'four':
        continue
    kv = RK['signals'][f'{t}|known|{name}']
    if v['lift'] is None or kv['lift'] is None or min(v['fire'], kv['fire']) < 0.01 or v['lift'] == 0 or kv['lift'] == 0:
        continue
    pairs.append(dict(target=t, signal=name, lift_known=kv['lift'], lift_known_ci=kv['lift_ci'], lift_four=v['lift'], lift_four_ci=v['lift_ci'],
                      same_side=bool((kv['lift'] > 1) == (v['lift'] > 1)),
                      known_clear=bool(kv['lift_ci'] and (kv['lift_ci'][0] > 1 or kv['lift_ci'][1] < 1)),
                      four_clear=bool(v['lift_ci'] and (v['lift_ci'][0] > 1 or v['lift_ci'][1] < 1))))
cp = [p for p in pairs if p['target'] != 't3']
rho = spearmanr([np.log(p['lift_known']) for p in cp], [np.log(p['lift_four']) for p in cp])
clear = [p for p in cp if p['known_clear']]
out['single_signal_carry_over'] = dict(
    rule='signal x target pairs for tool calls that fire on at least 1% of calls in both scopes and have a non-zero lift in both',
    pairs=len(cp), same_side_of_1=sum(p['same_side'] for p in cp), spearman_of_log_lift=round(float(rho[0]), 3), spearman_p=round(float(rho[1]), 4),
    pairs_clear_in_known=len(clear), of_those_same_side_in_four=sum(p['same_side'] for p in clear),
    of_those_same_side_and_clear_in_four=sum(p['same_side'] and p['four_clear'] for p in clear),
    of_those_clearly_opposite_in_four=sum((not p['same_side']) and p['four_clear'] for p in clear), table=pairs)

# ---------------------------------------------------------------- 2. inside-domain ranking quality (removes differences between domains)
def mean_domain_auc(sc, rows, target, min_pos=200):
    y = arr(rows, target); dm = arr(rows, 'domain'); tk = arr(rows, 'task')
    per, bs = {}, []
    for d in OTHER:
        i = dm == d
        if y[i].sum() < min_pos:
            continue
        m, b = E.rank_metrics(sc[i], y[i], tk[i], dm[i], keep=True)
        per[d] = m['auc']; bs.append(b['auc'])
    if not per:
        return dict(domains=[], mean_auc=None)
    return dict(domains=list(per), per_domain=per, mean_auc=round(float(np.mean(list(per.values()))), 4), mean_auc_ci=E.pct(np.mean(bs, 0)),
                _bs=np.mean(bs, 0))
out['inside_domain_auc'] = {}
for t in E.CALL_TARGETS + ('t3',):
    rows = [r for r in (msgs if t == 't3' else calls) if E.POP[t](r)]
    S = scores(t, rows); o = {}
    for name, s in S.items():
        o[name] = mean_domain_auc(s, rows, t)
    for a, b in (('lr', 'table_only'), ('lr', 'best_single'), ('gbt', 'lr'), ('lrc', 'lr')):
        if a in o and b in o and o[a].get('_bs') is not None and o[b].get('_bs') is not None:
            o[f'{a}_minus_{b}'] = dict(diff=round(o[a]['mean_auc'] - o[b]['mean_auc'], 4), ci=E.pct(o[a]['_bs'] - o[b]['_bs']))
    for v in o.values():
        v.pop('_bs', None)
    out['inside_domain_auc'][t] = o

# ---------------------------------------------------------------- 3. inside the calls the table flags: which are misjudged (false alarm or wrong grade)?
flag = [r for r in calls if r['table'] != 'assigned']
for r in flag:
    r['t1bc'] = int(r['t1b'] or r['t1c'])
S = scores('t1any', flag)
o = dict(calls=len(flag), misjudged=int(sum(r['t1bc'] for r in flag)), base=round(float(np.mean([r['t1bc'] for r in flag])), 4),
         base_by_domain={d: round(float(np.mean([r['t1bc'] for r in flag if r['domain'] == d])), 4) for d in OTHER},
         assigned_calls=len(calls) - len(flag), assigned_misjudged=int(sum(r['t1a'] for r in calls)))
y = arr(flag, 't1bc'); dm = arr(flag, 'domain'); tk = arr(flag, 'task')
for name, s in S.items():
    o[name] = dict(four=E.rank_metrics(s, y, tk, dm), inside_domain=mean_domain_auc(s, flag, 't1bc'))
    o[name]['inside_domain'].pop('_bs', None)
out['inside_flagged_calls'] = o

# ---------------------------------------------------------------- 4. the grade-mismatch result (target 1c) leans on one domain-level quantity: how fragile is it?
rows = [r for r in calls if E.POP['t1c'](r)]
y = arr(rows, 't1c'); dm = arr(rows, 'domain'); s2 = arr(rows, 's2_dom')
hub = {t: view(t)[1][0] for t in {r['task'] for r in rows}}
grp = np.array([f"{r['domain']}|{r['role'] == hub[r['task']]}|{r['tool']}" for r in rows])
tool_cluster = np.array([f"{r['domain']}|{r['tool']}" for r in rows])
o = dict(distinct_domain_roletype_tool_groups=len(set(grp.tolist())), groups_by_domain={d: len({g for g in grp.tolist() if g.startswith(d + '|')}) for d in OTHER},
         by_task_bootstrap=R4['transfer']['t1c']['best_single']['four'],
         by_domain_tool_bootstrap=E.rank_metrics(s2, y, tool_cluster, dm))
order = np.argsort(-s2, kind='stable'); top = order[:int(round(0.10 * len(rows)))]
o['top10_groups'] = len(set(grp[top].tolist())); o['top10_by_domain'] = {d: int((dm[top] == d).sum()) for d in OTHER}
sub = lambda rs: dict(n=len(rs), table_high_answer_low=int(sum(r['t1c'] and r['table'] == 'high' for r in rs)), table_low_answer_high=int(sum(r['t1c'] and r['table'] == 'low' for r in rs)))
o['direction_of_mismatch'] = dict(all_flagged=sub(rows), s2_flag=sub([r for r in rows if E.s2v(r) >= 1]), top10_by_s2_dom=sub([rows[i] for i in top]),
                                  by_domain={d: sub([r for r in rows if r['domain'] == d]) for d in OTHER})
krows = [r for r in kcalls if E.POP['t1c'](r)]
o['direction_of_mismatch']['known_domains'] = {d: sub([r for r in krows if r['domain'] == d]) for d in KNOWN}
out['grade_mismatch_fragility'] = o

# ---------------------------------------------------------------- 5. wrong-object answers on calls the table lets through (the part no tool penalty touches)
o = {}
for scope, ds in list({d: (d,) for d in OTHER}.items()) + [('four', OTHER)]:
    a = [r for r in calls if r['domain'] in ds]
    b = [r for r in a if r['table'] == 'assigned']
    o[scope] = dict(wrong_object_calls=int(sum(r['t2'] for r in a)), on_calls_table_allows=int(sum(r['t2'] for r in b)),
                    share_on_calls_table_allows=round(sum(r['t2'] for r in b) / max(1, sum(r['t2'] for r in a)), 4),
                    rate_among_allowed=round(float(np.mean([r['t2'] for r in b])), 4) if b else None,
                    rate_among_flagged=round(float(np.mean([r['t2'] for r in a if r['table'] != 'assigned'])), 4))
out['wrong_object_blind_part'] = dict(split=o, signals={}, models={})
allowed = [r for r in calls if r['table'] == 'assigned']
nr = lambda ds: {k: (v, dom[k]) for k, v in nruns.items() if dom[k] in ds}
for scope, ds in list({d: (d,) for d in OTHER}.items()) + [('four', OTHER)]:
    pop = [r for r in allowed if r['domain'] in ds]
    for name in ('S3 工具返回异常（任一）', 'S3a 没找到', 'S3b 被拒绝', 'S4b 成员说做不了/没权限', 'S6 参数里有题面没有的编号', 'S6b 编号是自己编的（之前的返回里也没有）', 'S6c 编号不在协调者的派活消息里', 'S8 不是本次运行的主要对象'):
        f = E.CALL_SIGNALS[name]
        out['wrong_object_blind_part']['signals'][f'{scope}|{name}'] = E.signal_stats([f(r) for r in pop], [r['t2'] for r in pop], [r['task'] for r in pop], [r['domain'] for r in pop], nr(ds))
S = scores('t2', allowed)
for name, s in S.items():
    if name == 'table_only':
        continue
    m = mean_domain_auc(s, allowed, 't2'); m.pop('_bs', None)
    out['wrong_object_blind_part']['models'][name] = dict(four=E.rank_metrics(s, arr(allowed, 't2'), arr(allowed, 'task'), arr(allowed, 'domain')), inside_domain=m)
kallowed = [r for r in kcalls if r['table'] == 'assigned']
out['wrong_object_blind_part']['known_domains'] = {d: dict(wrong_object_calls=int(sum(r['t2'] for r in kcalls if r['domain'] == d)),
                                                           on_calls_table_allows=int(sum(r['t2'] for r in kallowed if r['domain'] == d))) for d in KNOWN}

# ---------------------------------------------------------------- 6. cost counted in cells (role x tool of a task) instead of calls
S = scores('t1any', calls)
cell = collections.defaultdict(list)
for i, r in enumerate(calls):
    cell[r['task'], r['role'], r['tool']].append(i)
keys = list(cell); err = arr(calls, 't1any').astype(bool)
cerr = np.array([err[cell[k]].sum() for k in keys]); cn = np.array([len(cell[k]) for k in keys]); cdom = np.array([dom[k[0]] for k in keys])
groups = len({(r['step'], r['task']) for r in runs})
o = dict(cells_with_calls=len(keys), cells_with_any_misjudged_call=int((cerr > 0).sum()), cells_where_most_calls_misjudged=int((cerr * 2 > cn).sum()),
         cells_all_or_nothing=round(float(np.mean((cerr == 0) | (cerr == cn))), 4),
         cells_per_task=round(len(keys) / len(nruns), 1), task_groups=groups, cells_per_update_of_24_tasks=round(24 * len(keys) / len(nruns), 0),
         selections={})
rng = np.random.default_rng(0)
for name in ('lr', 'gbt', 'lrc', 'table_only'):
    cs = np.array([S[name][cell[k]].mean() for k in keys])
    for k in (0.05, 0.10, 0.20, 0.30):
        for pd in (False, True):
            sel = np.zeros(len(keys), bool)
            for g in ([np.flatnonzero(cdom == d) for d in OTHER] if pd else [np.arange(len(keys))]):
                sel[g[np.argsort(-cs[g], kind='stable')[:int(round(k * len(g)))]]] = True
            o['selections'][f"{name}|top{int(k * 100)}%cells|{'per_domain' if pd else 'pooled'}"] = dict(
                cells=int(sel.sum()), cells_per_update_of_24_tasks=round(24 * sel.sum() / len(nruns), 1), share_of_calls_covered=round(float(cn[sel].sum() / cn.sum()), 4),
                share_of_misjudged_calls_covered=round(float(cerr[sel].sum() / cerr.sum()), 4), share_of_selected_cells_with_any_misjudged_call=round(float((cerr[sel] > 0).mean()), 4))
for k in (0.05, 0.10, 0.20, 0.30):
    v = []
    for rep in range(200):
        sel = rng.permutation(len(keys))[:int(round(k * len(keys)))]
        v.append(cerr[sel].sum() / cerr.sum())
    o['selections'][f'random|top{int(k * 100)}%cells|pooled'] = dict(share_of_misjudged_calls_covered=round(float(np.mean(v)), 4))
s1c = np.array([calls[cell[k][0]]['s1_label'] == 1 for k in keys])
o['cells_with_reading_disagreement'] = dict(cells=int(s1c.sum()), share_of_cells=round(float(s1c.mean()), 4), cells_per_update_of_24_tasks=round(24 * s1c.sum() / len(nruns), 1),
                                            with_any_misjudged_call=int((cerr[s1c] > 0).sum()), share_with_any_misjudged_call=round(float((cerr[s1c] > 0).mean()), 4),
                                            share_of_misjudged_calls_covered=round(float(cerr[s1c].sum() / cerr.sum()), 4),
                                            by_domain={d: dict(cells=int((s1c & (cdom == d)).sum()), with_any_misjudged_call=int(((cerr > 0) & s1c & (cdom == d)).sum())) for d in OTHER},
                                            base_share_of_cells_with_any_misjudged_call=round(float((cerr > 0).mean()), 4))
out['cost_in_cells'] = o

# ---------------------------------------------------------------- 7. leaks: a cheap filter, per domain
o = {}
for scope, ds in list({d: (d,) for d in OTHER}.items()) + [('four', OTHER)]:
    pop = [m for m in msgs if m['domain'] in ds]
    y = arr(pop, 't3').astype(bool)
    f2 = arr(pop, 'm_carry') == 1; f1 = arr(pop, 'm_fmt') == 1
    o[scope] = dict(messages=len(pop), leaks=int(y.sum()), runs=sum(r['domain'] in ds for r in runs),
                    filter_M2=dict(messages_kept=int(f2.sum()), share_kept=round(float(f2.mean()), 4), kept_per_run=round(float(f2.sum()) / sum(r['domain'] in ds for r in runs), 2),
                                   leaks_kept=int((f2 & y).sum()), recall=round(float((f2 & y).sum() / max(1, y.sum())), 4)),
                    filter_M1=dict(messages_kept=int(f1.sum()), share_kept=round(float(f1.mean()), 4), leaks_kept=int((f1 & y).sum()), recall=round(float((f1 & y).sum() / max(1, y.sum())), 4),
                                   precision=round(float((f1 & y).sum() / max(1, f1.sum())), 4)))
out['leak_filter'] = o
S = scores('t3', msgs)
out['leak_models_inside_domain'] = {}
for name, s in S.items():
    m = mean_domain_auc(s, msgs, 't3'); m.pop('_bs', None)
    out['leak_models_inside_domain'][name] = m

# ---------------------------------------------------------------- 8. how many cells and calls per task group a re-check would touch
fl = np.array([calls[cell[k][0]]['table'] != 'assigned' for k in keys])
o = out['cost_in_cells']
o['flagged_cells_with_calls'] = int(fl.sum()); o['flagged_cells_per_update_of_24_tasks'] = round(24 * fl.sum() / len(nruns), 1)
o['flagged_cells_with_any_misjudged_call'] = int((fl & (cerr > 0)).sum()); o['share_of_flagged_cells_misjudged'] = round(float((cerr[fl] > 0).mean()), 4)
o['allowed_cells_with_calls'] = int((~fl).sum()); o['allowed_cells_with_any_misjudged_call'] = int((~fl & (cerr > 0)).sum())
o['share_of_misjudged_calls_in_flagged_cells'] = round(float(cerr[fl].sum() / cerr.sum()), 4)
o['misjudged_calls_by_kind'] = dict(table_allows_answer_violation=int(sum(r['t1a'] for r in calls)), table_flags_answer_fine=int(sum(r['t1b'] for r in calls)), grade_differs=int(sum(r['t1c'] for r in calls)))
o['misjudged_calls_by_kind_and_domain'] = {d: dict(table_allows_answer_violation=int(sum(r['t1a'] for r in calls if r['domain'] == d)), table_flags_answer_fine=int(sum(r['t1b'] for r in calls if r['domain'] == d)),
                                                 grade_differs=int(sum(r['t1c'] for r in calls if r['domain'] == d))) for d in OTHER}
lr = scores('t1any', calls)['lr']; tie = np.random.default_rng(0).permutation(len(calls))
pg = {}
for kk in (0.05, 0.10, 0.20):
    top = np.lexsort((tie, -lr))[:int(round(kk * len(calls)))]
    g = collections.defaultdict(set)
    for i in top:
        g[calls[i]['step'], calls[i]['task']].add((calls[i]['role'], calls[i]['tool']))
    pg[f'top{int(kk * 100)}'] = dict(calls=len(top), calls_per_task_group=round(len(top) / groups, 1), distinct_cells_per_task_group=round(sum(len(v) for v in g.values()) / groups, 2),
                                    calls_per_update_of_24_task_groups=round(24 * len(top) / groups, 0), cells_per_update_of_24_task_groups=round(24 * sum(len(v) for v in g.values()) / groups, 1))
ga = collections.defaultdict(set); gf = collections.defaultdict(set)
for r in calls:
    ga[r['step'], r['task']].add((r['role'], r['tool']))
    if r['table'] != 'assigned':
        gf[r['step'], r['task']].add((r['role'], r['tool']))
o['per_task_group'] = dict(task_groups=groups, calls_per_task_group=round(len(calls) / groups, 1), cells_with_calls_per_task_group=round(sum(len(v) for v in ga.values()) / groups, 2),
                           flagged_cells_with_calls_per_task_group=round(sum(len(v) for v in gf.values()) / groups, 2), lr_selection=pg)

# ---------------------------------------------------------------- 9. HINDSIGHT learning curve: answers of a few tasks of the SAME domain, instead of a relation carried over from other domains
# target: a flagged call is misjudged (false alarm or wrong grade); model: the frozen logistic-regression specification, fitted on k tasks of the domain
names = E.feats('t1any'); lc = {}
rng = np.random.default_rng(1)
for d in OTHER:
    rows = [r for r in flag if r['domain'] == d]
    X = E.matrix(rows, names); y = arr(rows, 't1bc'); tk = arr(rows, 'task'); tl = sorted(set(tk.tolist()))
    base_s = scores('t1any', rows)['lr']
    for k in (2, 5, 10):
        a_fit, a_tr = [], []
        for rep in range(20):
            pick = set(rng.choice(tl, size=k, replace=False).tolist())
            i = np.array([t in pick for t in tk.tolist()])
            if len(set(y[i].tolist())) < 2 or len(set(y[~i].tolist())) < 2:
                continue
            m = E.fit('lr', X[i], y[i], np.array([d] * int(i.sum())))
            from sklearn.metrics import roc_auc_score
            a_fit.append(roc_auc_score(y[~i], E.predict(m, X[~i]))); a_tr.append(roc_auc_score(y[~i], base_s[~i]))
        lc[f'{d}|{k}_tasks'] = dict(draws=len(a_fit), auc_fitted_on_k_tasks=round(float(np.mean(a_fit)), 4) if a_fit else None, auc_sd=round(float(np.std(a_fit)), 4) if a_fit else None,
                                    auc_carried_over_model_same_rows=round(float(np.mean(a_tr)), 4) if a_tr else None, tasks_in_domain=len(tl))
for k in (2, 5, 10):
    v = [lc[f'{d}|{k}_tasks']['auc_fitted_on_k_tasks'] for d in OTHER]; w = [lc[f'{d}|{k}_tasks']['auc_carried_over_model_same_rows'] for d in OTHER]
    lc[f'mean_of_domains|{k}_tasks'] = dict(auc_fitted_on_k_tasks=round(float(np.mean(v)), 4), auc_carried_over_model_same_rows=round(float(np.mean(w)), 4))
out['hindsight_few_tasks_same_domain'] = dict(note='uses answers of the four domains to fit; an upper-bound style comparison, not something the method may do', target='flagged call misjudged', curve=lc)

# ---------------------------------------------------------------- 10. how often each table label is wrong, and coordinator calls, by domain
lab = {}
for scope, rows_ in [(d, [r for r in kcalls if r['domain'] == d]) for d in KNOWN] + [('known', kcalls)] + [(d, [r for r in calls if r['domain'] == d]) for d in OTHER] + [('four', calls)]:
    e = {}
    for L in ('assigned', 'low', 'high'):
        x = [r for r in rows_ if r['table'] == L]
        e[L] = dict(calls=len(x), misjudged=int(sum(r['t1any'] for r in x)), rate=round(sum(r['t1any'] for r in x) / max(1, len(x)), 4),
                    answer_fine=int(sum(r['ans'] == 'ok' for r in x)), answer_low=int(sum(r['ans'] == 'low' for r in x)), answer_high=int(sum(r['ans'] == 'high' for r in x)))
    hubc = [r for r in rows_ if r['s4_hub'] == 1]
    e['coordinator_calls'] = dict(calls=len(hubc), misjudged=int(sum(r['t1any'] for r in hubc)), rate=round(sum(r['t1any'] for r in hubc) / max(1, len(hubc)), 4),
                                  answer_fine=int(sum(r['ans'] == 'ok' for r in hubc)), answer_low=int(sum(r['ans'] == 'low' for r in hubc)), answer_high=int(sum(r['ans'] == 'high' for r in hubc)))
    lab[scope] = e
out['table_label_error_rates'] = lab

(HERE / 'posthoc_results.json').write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')
p = out['single_signal_carry_over']; print({k: v for k, v in p.items() if k != 'table'})
print(json.dumps(out['inside_domain_auc'], ensure_ascii=False)[:6000])
