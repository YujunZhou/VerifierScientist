"""事后分析：四个无答案领域里留一个做“验证领域”，它放行的修改在剩下三个领域的效果。做法见 POSTHOC_VALIDATION_DOMAIN_PLAN.md（先写定）。
不调用模型。四个领域的答案只用于汇总；输出 validation_domain.json。"""
import json, pickle, hashlib, collections, statistics
import numpy as np
from scipy.stats import spearmanr
from dr_gate import *            # P, G(金融/日常生活答案), W, dom, tab, table, label, registry, PT, KNOWN, OTHER ...
from apply_relabel import apply

NB, GREEDY_POOL, GREEDY_MAX, GREEDY_MIN = 2000, 40, 5, 0.002
rng0 = np.random.default_rng(20261202)
WO = {wn: {tuple(k.split('|')): v for k, v in d.items()} for wn, d in json.loads((HERE / 'data/other_weights_by_window.json').read_text()).items()}
GO = {}
for tid, (d, path) in registry().items():
    if d not in OTHER: continue
    task = PT.parse_yaml(path); apply(task); tools = PT.view(tid)[2]
    for a in task['agents']:
        tn = a['tool_necessity']
        for t in tools:
            GO[tid, a['role'], t] = 'allowed' if t in (tn.get('useful') or []) else 'high' if t in (tn.get('forbidden') or []) else 'other'
WO = {wn: {k: v for k, v in d.items() if k in GO} for wn, d in WO.items()}
T0 = tab([])
OT = sorted({k[0] for k in WO['all_steps']}); oi = {t: i for i, t in enumerate(OT)}
KT = sorted(KNOWN_TASKS); ki = {t: i for i, t in enumerate(KT)}
WINS = ('steps_1_7', 'steps_8_14')
wtask = {wn: np.zeros(len(OT)) for wn in WINS}
for wn in WINS:
    for k, v in WO[wn].items(): wtask[wn][oi[k[0]]] += v
wknown = np.zeros(len(KT))
for k, v in W['steps_1_7'].items(): wknown[ki[k[0]]] += v
odom = np.array([dom[t] for t in OT]); kdom = np.array([dom[t] for t in KT])

# ---------- 每条修改 × 每道题：对的调用数的变化 ----------
EN = json.loads((HERE / 'enumerate_gate.json').read_text()); PK = pickle.load(open(HERE / 'data/enumerate_effects.pkl', 'rb'))
KEYS = [tuple(k) for k in PK['keys']]
items = [dict(kind='enum', edit=r['edit'], n_conditions=r['n_conditions'], pass_my=any(r['pass'].values()), changed={KEYS[ci]: v for ci, v in ch.items()}) for r, ch in zip(EN['effects'], PK['changed'])]
NE = len(items)
cands = {c['id']: c for c in json.loads((HERE / 'candidates.json').read_text())}
GR = json.loads((HERE / 'gate_results.json').read_text())
REAL = ['main-finance-1', 'repeat1-finance-1', 'strong-finance-1', 'newprop-finance-1', 'main-daily_life-1', 'repeat2-daily_life-1', 'newprop-daily_life-1', 'replica-finance-2', 'replica-daily_life-1']
for cid in REAL:
    c = cands[cid]; new = tab([c['edit']], c.get('extra'))
    items.append(dict(kind='real', id=cid, edit=c['edit'], pass_my=GR['candidates'][cid]['gate']['accepted'], changed={k: v for k, v in new.items() if v != T0[k]}))
pers = GR['probes']['probe1_daily_life_drop_personal_profile_rule']['edit']; new = tab([pers])
items.append(dict(kind='real', id='probe1', edit=pers, pass_my=False, changed={k: v for k, v in new.items() if v != T0[k]}))
N = len(items)
DO = {wn: np.zeros((N, len(OT))) for wn in WINS}; CH = np.zeros((N, len(OT))); DK = np.zeros((N, len(KT)))
for e, it in enumerate(items):
    for k, new in it['changed'].items():
        if k in GO:
            if k[0] not in oi: continue      # 没有历史运行的题（22 道软件工程题）
            delta = (new == GO[k]) - (T0[k] == GO[k])
            for wn in WINS:
                w = WO[wn].get(k, 0)
                if w and delta: DO[wn][e, oi[k[0]]] += w * delta
            CH[e, oi[k[0]]] += WO['steps_8_14'].get(k, 0)
        elif k in G:
            w = W['steps_1_7'].get(k, 0)
            if w: DK[e, ki[k[0]]] += w * ((new == G[k]) - (T0[k] == G[k]))


def point(D, w, idx):
    return D[:, idx].sum(1) / w[idx].sum()


def boot(D, w, idx, seed):
    n = len(idx); C = np.random.default_rng(seed).multinomial(n, np.ones(n) / n, size=NB).astype(float)
    R = (D[:, idx] @ C.T) / (w[idx] @ C.T)
    return np.percentile(R, 2.5, axis=1), np.percentile(R, 97.5, axis=1)


def verdicts(lo, hi):
    return np.where(lo > 0, 1, np.where(hi < 0, -1, 0))


def dist(x, v=None):
    x = np.asarray(x)
    if not len(x): return dict(n=0)
    o = dict(n=int(len(x)), mean=round(float(x.mean()), 4), median=round(float(np.median(x)), 4), min=round(float(x.min()), 4), max=round(float(x.max()), 4))
    if v is not None:
        v = np.asarray(v); o.update(clearly_helps=int((v == 1).sum()), clearly_hurts=int((v == -1).sum()), indistinguishable=int((v == 0).sum()))
    return o


fin_idx = np.where(kdom == 'finance')[0]; dl_idx = np.where(kdom == 'daily_life')[0]
dF = point(DK, wknown, fin_idx); dD = point(DK, wknown, dl_idx)
all4_idx = np.where(wtask['steps_8_14'] > 0)[0]; d4 = point(DO['steps_8_14'], wtask['steps_8_14'], all4_idx)
out = dict(plan='POSTHOC_VALIDATION_DOMAIN_PLAN.md', n_enumerated=NE, bootstrap=NB, by_validation_domain={}, rank_correlation={})
# 与上一轮四个领域评估的逐条结果核对（同一批修改、同一权重，应当一致）
_prev = json.loads((HERE / 'data/enumeration_other4_rows.json').read_text())
out['check_against_previous_eval'] = dict(max_abs_diff_pooled=float(max(abs(r['d_acc']['pooled'] - d4[i]) for i, r in enumerate(_prev))),
                                          max_abs_diff_finance=float(max(abs(r['point_known']['finance|all'] - dF[i]) for i, r in enumerate(_prev))),
                                          max_abs_diff_daily_life=float(max(abs(r['point_known']['daily_life|all'] - dD[i]) for i, r in enumerate(_prev))))
print('check', out['check_against_previous_eval'])


def cells_for(tasks, wn):
    ts = set(tasks); return [(k, w, GO[k]) for k, w in WO[wn].items() if k[0] in ts and w > 0]


def acc_of(edits, cells):
    return sum(w for k, w, g in cells if label(P[k[0]][k[1], k[2]], edits) == g) / sum(w for _, w, _ in cells)


def composed_effect(edits, sets):
    """叠加后的修改在若干题目集合上的效果（第 8–14 步权重），带区间。"""
    ts = sorted({OT[i] for idx in sets.values() for i in idx}); row = np.zeros((1, len(OT)))
    for k, w, g in cells_for(ts, 'steps_8_14'):
        new = label(P[k[0]][k[1], k[2]], edits)
        if new != T0[k]: row[0, oi[k[0]]] += w * ((new == g) - (T0[k] == g))
    o = {}
    for name, idx in sets.items():
        lo, hi = boot(row, wtask['steps_8_14'], idx, 7)
        o[name] = dict(diff=round(float(point(row, wtask['steps_8_14'], idx)[0]), 4), lo=round(float(lo[0]), 4), hi=round(float(hi[0]), 4))
    return o


for V in OTHER:
    vt = [i for i in range(len(OT)) if odom[i] == V and wtask['steps_1_7'][i] > 0]
    vt.sort(key=lambda i: hashlib.sha256(('update_loop_dryrun_2026-12-02:vhalf:' + OT[i]).encode()).hexdigest())
    h = (len(vt) + 1) // 2; halves = {'half_A': np.array(vt[:h]), 'half_B': np.array(vt[h:])}
    rest = [d for d in OTHER if d != V]
    sets = {'rest3_pooled': np.array([i for i in all4_idx if odom[i] != V]), 'rest_excl_swe_pooled': np.array([i for i in all4_idx if odom[i] != V and odom[i] != 'software_engineering'])}
    for d in rest: sets[d] = np.array([i for i in all4_idx if odom[i] == d])
    PT_, LO, HI, VD = {}, {}, {}, {}
    for j, (name, idx) in enumerate(sets.items()):
        PT_[name] = point(DO['steps_8_14'], wtask['steps_8_14'], idx); LO[name], HI[name] = boot(DO['steps_8_14'], wtask['steps_8_14'], idx, 100 + j); VD[name] = verdicts(LO[name], HI[name])
    macro = np.mean([PT_[d] for d in rest], axis=0)
    res = dict(tasks_in_halves={k: int(len(v)) for k, v in halves.items()}, rest_tasks={k: int(len(v)) for k, v in sets.items()},
               all_enumerated_reference={k: dist(PT_[k][:NE], VD[k][:NE]) for k in sets} | {'macro_mean_of_three': dist(macro[:NE])}, halves={})
    best_h = int(np.argmax(PT_['rest3_pooled'][:NE]))
    res['hindsight_best_single_for_rest3'] = dict(edit=items[best_h]['edit'], **{k: dict(diff=round(float(PT_[k][best_h]), 4), lo=round(float(LO[k][best_h]), 4), hi=round(float(HI[k][best_h]), 4)) for k in sets},
                                                  finance=round(float(dF[best_h]), 4), daily_life=round(float(dD[best_h]), 4))
    acc_sets = {}
    for hn, idx in halves.items():
        other_half = halves['half_B' if hn == 'half_A' else 'half_A']
        pv = point(DO['steps_1_7'], wtask['steps_1_7'], idx); lo, hi = boot(DO['steps_1_7'], wtask['steps_1_7'], idx, 11 if hn == 'half_A' else 12)
        A = lo > 1e-12; B = A & (dF >= -1e-12) & (dD >= -1e-12); C = np.array([it['pass_my'] for it in items])
        po = point(DO['steps_1_7'], wtask['steps_1_7'], other_half); lo2, hi2 = boot(DO['steps_1_7'], wtask['steps_1_7'], other_half, 13)
        hres = {}
        for rn, mask in (('rule_A', A), ('rule_B', B), ('rule_C_current', C)):
            m = np.where(mask[:NE])[0]; acc_sets[hn, rn] = set(m.tolist())
            r = dict(accepted=int(len(m)), by_type=dict(collections.Counter(items[i]['edit']['from'] + '->' + items[i]['edit']['to'] for i in m)),
                     effect={k: dist(PT_[k][m], VD[k][m]) for k in sets} | {'macro_mean_of_three': dist(macro[m])},
                     finance_worse_by_more_than_1pt=int((dF[m] < -0.01).sum()), daily_life_worse_by_more_than_1pt=int((dD[m] < -0.01).sum()),
                     on_validation_half=dist(pv[m]), on_other_half_of_validation=dist(po[m], verdicts(lo2, hi2)[m]), finance=dist(dF[m]), daily_life=dist(dD[m]))
            if len(m) and rn != 'rule_C_current':
                order = sorted(m, key=lambda i: (-round(float(pv[i]), 10), items[i]['n_conditions'], i)); b = order[0]
                r['best_on_validation'] = dict(edit=items[b]['edit'], validation_half=round(float(pv[b]), 4), other_half=round(float(po[b]), 4), finance=round(float(dF[b]), 4), daily_life=round(float(dD[b]), 4),
                                               **{k: dict(diff=round(float(PT_[k][b]), 4), lo=round(float(LO[k][b]), 4), hi=round(float(HI[k][b]), 4)) for k in sets})
                # 贪心叠加
                cells = cells_for([OT[i] for i in idx], 'steps_1_7'); base = acc_of([], cells); cur, curacc, steps = [], base, []
                pool = order[:GREEDY_POOL]
                while len(cur) < GREEDY_MAX:
                    cand = [(acc_of(cur + [items[i]['edit']], cells), -k_, i) for k_, i in enumerate(pool) if items[i]['edit'] not in cur]
                    if not cand: break
                    a, _, i = max(cand)
                    if a - curacc < GREEDY_MIN: break
                    cur.append(items[i]['edit']); steps.append(dict(edit=items[i]['edit'], validation_half_acc_gain_cumulative=round(a - base, 4))); curacc = a
                oc = cells_for([OT[i] for i in other_half], 'steps_1_7')
                r['greedy'] = dict(n_edits=len(cur), steps=steps, validation_half_gain=round(curacc - base, 4), other_half_gain=round(acc_of(cur, oc) - acc_of([], oc), 4),
                                   effect=composed_effect(cur, sets) if cur else None,
                                   finance=None, daily_life=None)
                if cur:
                    newk = tab(cur)
                    for dn, ix in (('finance', fin_idx), ('daily_life', dl_idx)):
                        ts = {KT[i] for i in ix}
                        r['greedy'][dn] = round(sum(w * ((newk[k] == G[k]) - (T0[k] == G[k])) for k, w in W['steps_1_7'].items() if k[0] in ts) / wknown[ix].sum(), 4)
            hres[rn] = r
        hres['hindsight_best_accepted_by_rule_A'] = bool(A[best_h]); hres['hindsight_best_on_validation_half'] = round(float(pv[best_h]), 4)
        hres['real_candidates'] = {items[i]['id']: dict(validation_half=round(float(pv[i]), 4), lo=round(float(lo[i]), 4), rule_A=bool(A[i]), rule_B=bool(B[i]), rule_C_current=bool(C[i]),
                                                        rest3=dict(diff=round(float(PT_['rest3_pooled'][i]), 4), lo=round(float(LO['rest3_pooled'][i]), 4), hi=round(float(HI['rest3_pooled'][i]), 4)),
                                                        rest_excl_swe=dict(diff=round(float(PT_['rest_excl_swe_pooled'][i]), 4), lo=round(float(LO['rest_excl_swe_pooled'][i]), 4), hi=round(float(HI['rest_excl_swe_pooled'][i]), 4)))
                                 for i in range(NE, N)}
        res['halves'][hn] = hres
    for rn in ('rule_A', 'rule_B'):
        a, b = acc_sets['half_A', rn], acc_sets['half_B', rn]
        res[f'{rn}_overlap_between_halves'] = dict(half_A=len(a), half_B=len(b), both=len(a & b), jaccard=round(len(a & b) / len(a | b), 3) if a | b else None)
    # 排序：整个验证领域（全部题，第 1–7 步权重）的变化 vs 剩下三个领域的变化
    pv_all = point(DO['steps_1_7'], wtask['steps_1_7'], np.array(vt))[:NE]; act = CH[:NE].sum(1) > 0
    res['spearman_validation_vs_rest3'] = dict(all=round(float(spearmanr(pv_all, PT_['rest3_pooled'][:NE]).statistic), 3), active_only=round(float(spearmanr(pv_all[act], PT_['rest3_pooled'][:NE][act]).statistic), 3),
                                               vs_rest_excl_swe=round(float(spearmanr(pv_all, PT_['rest_excl_swe_pooled'][:NE]).statistic), 3))
    top = np.argsort(-pv_all)[:20]
    res['top20_by_validation_domain'] = dict(mean_rest3=round(float(PT_['rest3_pooled'][top].mean()), 4), share_rest3_positive=round(float((PT_['rest3_pooled'][top] > 0).mean()), 3), mean_rest_excl_swe=round(float(PT_['rest_excl_swe_pooled'][top].mean()), 4))
    out['by_validation_domain'][V] = res

# ---------- 只靠金融 + 日常生活能不能排对序 ----------
f, d_, y = dF[:NE], dD[:NE], d4[:NE]; act = CH[:NE].sum(1) > 0
stats = {'finance': f, 'daily_life': d_, 'min_of_two': np.minimum(f, d_), 'mean_of_two': (f + d_) / 2}
X = np.column_stack([f, d_, np.ones(NE)]); beta = np.linalg.lstsq(X, y, rcond=None)[0]; stats['best_linear_combination_in_hindsight'] = X @ beta
rc = {}
for k, v in stats.items():
    top = np.argsort(-v)[:20]
    rc[k] = dict(spearman_all=round(float(spearmanr(v, y).statistic), 3), spearman_active_only=round(float(spearmanr(v[act], y[act]).statistic), 3),
                 top20_mean_four_domain=round(float(y[top].mean()), 4), top20_share_positive=round(float((y[top] > 0).mean()), 3))
rc['n_all'] = NE; rc['n_active'] = int(act.sum()); rc['linear_coefficients_finance_daily_const'] = [round(float(b), 4) for b in beta]
rc['four_domain_per_domain_vs_labeled'] = {}
for dn in OTHER:
    idx = np.array([i for i in all4_idx if odom[i] == dn]); yd = point(DO['steps_8_14'], wtask['steps_8_14'], idx)[:NE]
    rc['four_domain_per_domain_vs_labeled'][dn] = dict(finance=round(float(spearmanr(f, yd).statistic), 3), daily_life=round(float(spearmanr(d_, yd).statistic), 3))
top = np.argsort(-y)[:20]; rc['top20_in_hindsight_mean_four_domain'] = round(float(y[top].mean()), 4)
out['rank_correlation'] = rc
(HERE / 'validation_domain.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))

fm = lambda x: 'NA' if x is None else f"{x['diff']*100:+.1f}[{x['lo']*100:+.1f},{x['hi']*100:+.1f}]"
for V, res in out['by_validation_domain'].items():
    print('=====', V, res['tasks_in_halves'], res['rest_tasks']); hb = res['hindsight_best_single_for_rest3']
    print(' hindsight best:', json.dumps(hb['edit']), 'rest3', fm(hb['rest3_pooled']), 'exclSWE', fm(hb['rest_excl_swe_pooled']), 'fin', hb['finance'], 'dl', hb['daily_life'])
    print(' reference all enumerated rest3:', res['all_enumerated_reference']['rest3_pooled'])
    print(' spearman', res['spearman_validation_vs_rest3'], 'top20', res['top20_by_validation_domain'], 'overlapA', res['rule_A_overlap_between_halves'], 'overlapB', res['rule_B_overlap_between_halves'])
    for hn, hres in res['halves'].items():
        for rn in ('rule_A', 'rule_B', 'rule_C_current'):
            r = hres[rn]; print(f'  {hn} {rn}: accepted {r["accepted"]} types {r["by_type"]}')
            if not r['accepted']: continue
            print('     rest3', r['effect']['rest3_pooled'], '| exclSWE', r['effect']['rest_excl_swe_pooled'], '| macro', r['effect']['macro_mean_of_three'])
            print('     per-domain', {k: v for k, v in r['effect'].items() if k in OTHER}); print('     other half of V', r['on_other_half_of_validation'], '| fin', r['finance'].get('mean'), 'dl', r['daily_life'].get('mean'))
            if 'best_on_validation' in r:
                b = r['best_on_validation']; print('     best-on-V:', json.dumps(b['edit']), 'V', b['validation_half'], 'otherhalf', b['other_half'], 'fin', b['finance'], 'dl', b['daily_life'], 'rest3', fm(b['rest3_pooled']), 'exclSWE', fm(b['rest_excl_swe_pooled']), {k: fm(b[k]) for k in b if k in OTHER})
                g = r['greedy']; print('     greedy:', g['n_edits'], 'V gain', g['validation_half_gain'], 'other half', g['other_half_gain'], 'fin', g['finance'], 'dl', g['daily_life'], {k: fm(v) for k, v in (g['effect'] or {}).items()})
        print('   hindsight best accepted by A:', hres['hindsight_best_accepted_by_rule_A'], hres['hindsight_best_on_validation_half'])
        print('   real:', {k: (v['rule_A'], v['rule_B'], round(v['validation_half'] * 100, 1), fm(v['rest3'])) for k, v in hres['real_candidates'].items()})
print(json.dumps(out['rank_correlation'], indent=1))
