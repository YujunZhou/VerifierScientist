"""Design-domain step (finance + daily life only; their answers may be used by the method).
1. every signal x target: base rate, precision, recall, lift, flags per run;
2. fit the two frozen model types per target; held-out-task performance inside the two domains; finance <-> daily-life swap;
3. choose the best single signal per target;
4. save the fitted models and write FROZEN.json (hashes of the signal code, the feature list, the models).
Does not load anything from the four no-answer domains."""
import json, pickle, hashlib, collections
import numpy as np
from sa_common import *
from targets import attach
import evalib as E

F = json.load(open(HERE / 'features_known.json'))
calls, msgs = attach(F['calls'], F['messages'], KNOWN)
assert {c['domain'] for c in calls} == set(KNOWN)
runs = load_runs(KNOWN)
nruns = collections.Counter(r['task'] for r in runs); dom = {r['task']: r['domain'] for r in runs}
SCOPES = {'finance': ('finance',), 'daily_life': ('daily_life',), 'known': KNOWN}
res = dict(note='finance + daily life only', signals={}, models={}, best_single={}, swap={})

# ---------------------------------------------------------------- 1. single signals
def sig_table(rows, sigs, targets, scopes):
    out = {}
    for t in targets:
        for sc, ds in scopes.items():
            pop = [r for r in rows if r['domain'] in ds and E.POP[t](r)]
            nr = {k: (v, dom[k]) for k, v in nruns.items() if dom[k] in ds}
            y = [r[t] for r in pop]; tk = [r['task'] for r in pop]; dm = [r['domain'] for r in pop]
            for name, f in sigs.items():
                out[f'{t}|{sc}|{name}'] = E.signal_stats([f(r) for r in pop], y, tk, dm, nr)
    return out
res['signals'].update(sig_table(calls, E.CALL_SIGNALS, E.CALL_TARGETS, SCOPES))
res['signals'].update(sig_table(msgs, E.MSG_SIGNALS, ('t3',), SCOPES))

# ---------------------------------------------------------------- 2-3. models
MODELS = {}
arr = lambda rows, k: np.array([r[k] for r in rows])
for t in E.CALL_TARGETS + ('t3',):
    rows = [r for r in (msgs if t == 't3' else calls) if E.POP[t](r)]
    names = E.feats(t)
    X = E.matrix(rows, names); y = arr(rows, t); dm = arr(rows, 'domain'); tk = arr(rows, 'task')
    single = E.oriented_single(rows, y, [f for f in names if not f.startswith('table_')])
    best = max(single, key=lambda f: single[f][0])
    res['best_single'][t] = dict(feature=best, sign=single[best][1], auc_known=single[best][0], all=single)
    for kind in ('lr', 'gbt'):
        m = E.fit(kind, X, y, dm)
        MODELS[t, kind] = m
        cv = E.cv_scores(kind, X, y, dm, tk)
        o = dict(features=names, n=len(y), positives=int(y.sum()))
        o['in_sample'] = {sc: E.rank_metrics(E.predict(m, X)[np.isin(dm, ds)], y[np.isin(dm, ds)], tk[np.isin(dm, ds)], dm[np.isin(dm, ds)]) for sc, ds in SCOPES.items()}
        o['held_out_tasks'] = {sc: E.rank_metrics(cv[np.isin(dm, ds)], y[np.isin(dm, ds)], tk[np.isin(dm, ds)], dm[np.isin(dm, ds)]) for sc, ds in SCOPES.items()}
        if kind == 'lr':
            lr = m.named_steps['logisticregression']
            o['standardised_coefficients'] = {n: round(float(c), 4) for n, c in zip(names, lr.coef_[0])}
        res['models'][f'{t}|{kind}'] = o
        # swap: fit on one domain, score the other
        for a, b in (('finance', 'daily_life'), ('daily_life', 'finance')):
            ia, ib = dm == a, dm == b
            if y[ia].sum() == 0 or y[ia].sum() == ia.sum():
                res['swap'][f'{t}|{kind}|{a}->{b}'] = dict(skipped='no positives in the fitting domain')
                continue
            ms = E.fit(kind, X[ia], y[ia], dm[ia])
            res['swap'][f'{t}|{kind}|{a}->{b}'] = E.rank_metrics(E.predict(ms, X[ib]), y[ib], tk[ib], dm[ib])
    # compact variant: logistic regression on the features whose direction agrees between the two labeled domains
    if t != 't3':
        cn = E.consistent_features(rows, t, names)
        res['models'][f'{t}|lrc'] = dict(features=cn)
        if cn:
            Xc = E.matrix(rows, cn); mc = E.fit('lr', Xc, y, dm); MODELS[t, 'lrc'] = mc
            cvc = E.cv_scores('lr', Xc, y, dm, tk)
            res['models'][f'{t}|lrc'].update(
                held_out_tasks={sc: E.rank_metrics(cvc[np.isin(dm, ds)], y[np.isin(dm, ds)], tk[np.isin(dm, ds)], dm[np.isin(dm, ds)]) for sc, ds in SCOPES.items()},
                standardised_coefficients={n: round(float(c), 4) for n, c in zip(cn, mc.named_steps['logisticregression'].coef_[0])})
    # comparators inside the design domains: best single signal, table only
    v = np.array([E.value(r, best) for r in rows]) * single[best][1]
    res['models'][f'{t}|best_single'] = {sc: E.rank_metrics(v[np.isin(dm, ds)], y[np.isin(dm, ds)], tk[np.isin(dm, ds)], dm[np.isin(dm, ds)]) for sc, ds in SCOPES.items()}
    if t in ('t1any', 't2'):
        Xt = E.matrix(rows, ['table_low', 'table_high'])
        mt = E.fit('lr', Xt, y, dm); MODELS[t, 'table_only'] = mt
        cvt = E.cv_scores('lr', Xt, y, dm, tk)
        res['models'][f'{t}|table_only'] = {sc: E.rank_metrics(cvt[np.isin(dm, ds)], y[np.isin(dm, ds)], tk[np.isin(dm, ds)], dm[np.isin(dm, ds)]) for sc, ds in SCOPES.items()}
    if t == 't3':        # secondary variant declared in the protocol notes: fit on finance alone (daily life has no leak answers)
        i = dm == 'finance'
        for kind in ('lr', 'gbt'):
            MODELS['t3_finance_only', kind] = E.fit(kind, X[i], y[i], dm[i])

pickle.dump(MODELS, open(HERE / 'models_frozen.pkl', 'wb'))
(HERE / 'known_results.json').write_text(json.dumps(res, indent=1, ensure_ascii=False) + '\n')
h = lambda p: hashlib.sha256((HERE / p).read_bytes()).hexdigest()
frozen = dict(frozen_at='before any answer of the four no-answer domains was joined to a signal',
              files={p: h(p) for p in ('signals.py', 'features.py', 'evalib.py', 'targets.py', 'sa_common.py', 'score_four.py', 'models_frozen.pkl', 'features_known.json')},
              call_signals=list(E.CALL_SIGNALS), message_signals=list(E.MSG_SIGNALS),
              model_features={t: E.feats(t) for t in E.CALL_TARGETS + ('t3',)},
              compact_model_features={t: res['models'][f'{t}|lrc']['features'] for t in E.CALL_TARGETS},
              model_spec=dict(lr='StandardScaler + LogisticRegression(C=1.0, L2), domains equally weighted',
                              lrc='same logistic regression on compact_model_features (features whose single-feature direction agrees in finance and daily life, each at least 0.03 AUC from chance)',
                              gbt='HistGradientBoostingClassifier(max_depth=3, max_iter=100, learning_rate=0.1, min_samples_leaf=100, random_state=0), domains equally weighted'),
              best_single={t: dict(feature=v['feature'], sign=v['sign']) for t, v in res['best_single'].items()},
              lr_coefficients={k.split('|')[0]: v['standardised_coefficients'] for k, v in res['models'].items() if k.endswith('|lr')})
(HERE / 'FROZEN.json').write_text(json.dumps(frozen, indent=1, ensure_ascii=False) + '\n')
# ---------------------------------------------------------------- console summary
for t in E.CALL_TARGETS + ('t3',):
    print('==', t, 'best single', res['best_single'][t]['feature'], res['best_single'][t]['sign'], res['best_single'][t]['auc_known'])
    for kind in ('lr', 'gbt'):
        o = res['models'][f'{t}|{kind}']
        for sc in SCOPES:
            a, b = o['in_sample'][sc], o['held_out_tasks'][sc]
            print(f"   {kind:4s} {sc:10s} base={b.get('base')} in-sample AUC={a.get('auc')} held-out AUC={b.get('auc')} {b.get('auc_ci')} p@5={b.get('precision@5')} p@10={b.get('precision@10')} r@10={b.get('recall@10')}")
    for k, v in res['swap'].items():
        if k.startswith(t + '|'):
            print('   swap', k, v.get('auc'), v.get('auc_ci'), 'p@10', v.get('precision@10'), 'base', v.get('base'))
    if t != 't3':
        o = res['models'][f'{t}|lrc']; print('   lrc features', o['features'], {sc: v.get('auc') for sc, v in o.get('held_out_tasks', {}).items()})
    print('   best single:', {sc: (v.get('auc'), v.get('precision@10')) for sc, v in res['models'][f'{t}|best_single'].items()})
