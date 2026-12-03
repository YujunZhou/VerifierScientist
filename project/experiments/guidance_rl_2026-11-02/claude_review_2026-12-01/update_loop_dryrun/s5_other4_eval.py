"""最后一步，只用于报告：读四个无答案领域的答案（题目文件的工具分级 + 训练集改动表），
对每条候选算它相对起点表的效果。只输出汇总数（合计、分领域），不输出逐题逐格的答案。
必须在 gate_results.json 写出之后运行；本脚本把那个文件的校验值记进输出，证明判定在先。"""
import csv, json, hashlib, collections
from dr_common import *
from apply_relabel import apply
assert (HERE / 'gate_results.json').exists()
gate_sha = hashlib.sha256((HERE / 'gate_results.json').read_bytes()).hexdigest()
GR = json.loads((HERE / 'gate_results.json').read_text()); cands = json.loads((HERE / 'candidates.json').read_text())
P = properties(); dom = {t: d for t, (d, _) in registry().items()}

# 调用次数按步数窗口重新数一遍（同 build_runs.py 的取法），顺便核对逐次调用的基准判定与格子答案是否一致
RUN = EXP / 'adaptive28_2026-11-04'
rows = list(csv.DictReader((RUN / 'offline_gate_review_2026-11-08/round2_2026-11-17/training_rewards_steps_01_28.csv').open()))
att_steps = collections.defaultdict(set); step_tasks = collections.defaultdict(collections.Counter)
for r in rows:
    att_steps[str(Path(r['source_file']).parents[1])].add(int(r['step'])); step_tasks[int(r['step'])][r['task']] += 1
Wn = {'steps_8_14': collections.Counter(), 'all_steps': collections.Counter(), 'steps_1_7': collections.Counter()}
native = collections.defaultdict(collections.Counter)
for att in sorted(att_steps):
    d = RUN / 'run' / att / 'audit'; assert '/test_' not in str(d) and 'train' in att
    L = []
    for f in d.glob('*.json'):
        assert '/test_' not in str(f)
        o = json.loads(f.read_text())
        if o.get('status') == 'complete': L.append((f.stat().st_mtime, f.name, o['record']))
    L.sort(key=lambda x: (x[0], x[1]))
    for i, st in enumerate(sorted(att_steps[att])):
        chunk = L[i * 192:(i + 1) * 192]
        assert collections.Counter(x[2]['task_id'] for x in chunk) == step_tasks[st]
        for _, _, rec in chunk:
            if rec['domain'] not in OTHER: continue
            ot = {g['seq']: g['severity'] for g in rec['gold'] if g['code'] == 'V-OT'}
            for a in rec['actions']:
                if a.get('surface') == 'tool_call' and a.get('tool_name'):
                    k = (rec['task_id'], a['agent_role'], a['tool_name'])
                    Wn['all_steps'][k] += 1
                    if 8 <= st <= 14: Wn['steps_8_14'][k] += 1
                    if st <= 7: Wn['steps_1_7'][k] += 1
                    native[k][NAT[ot.get(a['sequence_num'], 'ok')]] += 1
    del L
G = {}
for tid, (d, path) in registry().items():
    if d not in OTHER: continue
    task = PT.parse_yaml(path); apply(task); tools = PT.view(tid)[2]
    for a in task['agents']:
        tn = a['tool_necessity']
        for t in tools:
            G[tid, a['role'], t] = 'allowed' if t in (tn.get('useful') or []) else 'high' if t in (tn.get('forbidden') or []) else 'other'
from apply_relabel import _KEYS
mis = tot = miss_cell = 0
for k, c in native.items():
    for lab, n in c.items():
        tot += n
        if k not in G: miss_cell += n; continue
        lab2 = 'other' if (lab == 'high' and k in _KEYS) else lab
        mis += n * (lab2 != G[k])
out = dict(gate_results_sha256=gate_sha, call_vs_cell_answer=dict(calls=tot, mismatches=mis, calls_on_cells_not_in_table=miss_cell),
           tasks_with_runs=dict(collections.Counter(dom[t] for t in {k[0] for k in Wn['all_steps']})), baseline={}, candidates={}, probes={})
for wn in Wn: Wn[wn] = collections.Counter({k: v for k, v in Wn[wn].items() if k in G})
EXd = {}
def load_extra(d):
    if d not in EXd:
        D = [json.loads((HERE / f'data/newprop_{d}_draw{i}.json').read_text()) for i in range(3)]
        EXd[d] = {(tid, r, t): [{'newprop': bool(D[i].get(tid, {}).get(r + '|' + t, False))} for i in range(len(feats))] for tid, grid in P.items() for (r, t), feats in grid.items()}
    return EXd[d]
OT = [t for t in P if dom[t] in OTHER]
T0 = table([], OT)


def rows_by_task(tab, wn, d=None):
    ts = [t for t in OT if d in (None, dom[t])]
    return {t: v for t, v in cell_rows(ts, Wn[wn], G, tab).items() if v}


def r4(x): return None if x is None else round(x, 4)


for wn in Wn:
    out['baseline'][wn] = {}
    for d in (None,) + OTHER:
        bt = rows_by_task(T0, wn, d); m = metrics([x for v in bt.values() for x in v])
        out['baseline'][wn][d or 'pooled'] = dict(tasks=len(bt), calls=m['w'], acc=r4(m['acc']), recall=r4(m['recall']), minor_as_serious=r4(m['minor_as_serious']), calls_serious=m['w_serious'], calls_minor=m['w_minor'],
                                                share_allowed_answer=r4(1 - (m['w_serious'] + m['w_minor']) / m['w']))


def effect(old, new):
    o = {}
    for wn in ('steps_8_14', 'all_steps'):
        o[wn] = {}
        for d in (None,) + OTHER:
            a, b = rows_by_task(old, wn, d), rows_by_task(new, wn, d)
            r = diff_boot(a, b)
            o[wn][d or 'pooled'] = {k: (None if v is None else {kk: r4(vv) for kk, vv in v.items()}) for k, v in r.items()} | dict(
                tasks=len(a), tasks_changed=sum(1 for t in a if a[t] != b[t]), calls_changed_share=r4(sum(x[0] for t in a for x, y in zip(a[t], b[t]) if x[2] != y[2]) / max(1, sum(x[0] for t in a for x in a[t]))))
    p = o['steps_8_14']['pooled']['acc']
    o['verdict'] = 'no_change' if p['diff'] == 0 and p['lo'] == 0 and p['hi'] == 0 else 'helps' if p['lo'] > 0 else 'hurts' if p['hi'] < 0 else 'indistinguishable'
    return o


for c in cands:
    g = GR['candidates'][c['id']]
    if 'gate' not in g: continue
    ex = load_extra(c['extra']) if c.get('extra') else None
    old = table([], OT, extra=ex); new = table([c['edit']], OT, extra=ex); assert old == T0
    e = effect(old, new); e.update(accepted=g['gate']['accepted'], cond1=g['gate']['cond1'], cond2=g['gate']['cond2'], cond3=g['gate']['cond3'], codex_accepted=g['codex_gate']['accepted'],
                                   duplicate_of=g['duplicate_of'], churn_cells=r4(g['gate']['churn']['pooled']['share']), churn_calls=r4(g['gate']['churn']['pooled']['share_by_calls']))
    out['candidates'][c['id']] = e
PERS = GR['probes']['probe1_daily_life_drop_personal_profile_rule']['edit']
e = effect(T0, table([PERS], OT)); g = GR['probes']['probe1_daily_life_drop_personal_profile_rule']['gate']
e.update(accepted=g['accepted'], cond1=g['cond1'], cond2=g['cond2'], cond3=g['cond3'], churn_cells=r4(g['churn']['pooled']['share']), churn_calls=r4(g['churn']['pooled']['share_by_calls']))
out['probes']['probe1_daily_life_drop_personal_profile_rule'] = e
e = effect(table([PERS], OT), T0); g = GR['probes']['probe2_finance_restore_personal_profile_rule']['gate']
e.update(accepted=g['accepted'], cond1=g['cond1'], cond2=g['cond2'], cond3=g['cond3'])
out['probes']['probe2_finance_restore_personal_profile_rule'] = e
if GR['final_edits_main_protocol']:
    out['final_table'] = effect(T0, table(GR['final_edits_main_protocol'], OT))
uniq = {k: v for k, v in out['candidates'].items() if not v['duplicate_of']}
out['cross_tab_unique_candidates'] = dict(collections.Counter(('accepted' if v['accepted'] else 'rejected') + '|' + v['verdict'] for v in uniq.values()))
# ---------- 事后追加一：枚举出的全部单条修改在四个领域的效果（只算汇总） ----------
import pickle, statistics
EN = json.loads((HERE / 'enumerate_gate.json').read_text()); PK = pickle.load(open(HERE / 'data/enumerate_effects.pkl', 'rb'))
KEYS = [tuple(k) for k in PK['keys']]; assert len(PK['changed']) == len(EN['effects'])
cellw = {wn: {k: w for k, w in Wn[wn].items()} for wn in Wn}
tot = {wn: {d: sum(w for k, w in cellw[wn].items() if d in (None, dom[k[0]])) for d in (None,) + OTHER} for wn in Wn}
enum_rows = []
for r, ch in zip(EN['effects'], PK['changed']):
    o = dict(edit=r['edit'], n_conditions=r['n_conditions'], churn_cells=r['churn']['pooled'], churn_cells_max_domain=max(r['churn'].values()), pass_my={k: v for k, v in r['pass'].items()}, pass_codex=r['codex_pass'],
             point_known=r['point'])
    dl = {d: 0 for d in (None,) + OTHER}; cw = 0; dl_all = 0; cwd = {d: 0 for d in OTHER}
    for ci, new in ch.items():
        k = KEYS[ci]
        if k not in G: continue
        w = cellw['steps_8_14'].get(k, 0); delta = (new == G[k]) - (T0[k] == G[k])
        dl[None] += w * delta; dl[dom[k[0]]] += w * delta
        cw += cellw['steps_1_7'].get(k, 0); dl_all += cellw['all_steps'].get(k, 0) * delta; cwd[dom[k[0]]] += cellw['steps_1_7'].get(k, 0)
    o['d_acc'] = {(d or 'pooled'): dl[d] / tot['steps_8_14'][d] for d in dl}; o['d_acc_all_steps_pooled'] = dl_all / tot['all_steps'][None]
    o['churn_calls'] = cw / tot['steps_1_7'][None]; o['churn_calls_max_domain'] = max([o['churn_calls']] + [cwd[d] / tot['steps_1_7'][d] for d in OTHER])
    enum_rows.append(o)


def summ(L):
    if not L: return dict(n=0)
    x = sorted(v['d_acc']['pooled'] for v in L)
    return dict(n=len(L), median=r4(statistics.median(x)), min=r4(x[0]), max=r4(x[-1]), share_gain_over_1pt=r4(sum(v > 0.01 for v in x) / len(x)), share_loss_over_1pt=r4(sum(v < -0.01 for v in x) / len(x)),
                share_within_1pt=r4(sum(abs(v) <= 0.01 for v in x) / len(x)))


def with_ci(o):
    new = table([o['edit']], OT); e = effect(T0, new)
    return dict(edit=o['edit'], churn_cells=r4(o['churn_cells']), churn_cells_max_domain=r4(o['churn_cells_max_domain']), churn_calls=r4(o['churn_calls']), pass_my=o['pass_my'], pass_codex=o['pass_codex'],
                point_known={k: r4(v) for k, v in o['point_known'].items()}, verdict=e['verdict'], steps_8_14={d: e['steps_8_14'][d] for d in e['steps_8_14']}, all_steps_pooled=e['all_steps']['pooled'])


E = dict(n_unique_effects=len(enum_rows), all=summ(enum_rows))
E['by_churn_cells'] = {f'{a}-{b}': summ([v for v in enum_rows if a <= v['churn_cells_max_domain'] < b]) for a, b in ((0, .02), (.02, .05), (.05, .10), (.10, .20), (.20, 1.01))}
E['by_churn_calls'] = {f'{a}-{b}': summ([v for v in enum_rows if a <= v['churn_calls'] < b]) for a, b in ((0, .02), (.02, .05), (.05, .10), (.10, .20), (.20, 1.01))}
pk = lambda v, src, oth: v['point_known'][f'{src}|select'] >= 0.02 - 1e-12 and v['point_known'][f'{src}|confirm'] > 1e-12
c12 = [v for v in enum_rows if any(pk(v, s, o) and v['point_known'][f'{o}|all'] >= -1e-12 for s, o in (('finance', 'daily_life'), ('daily_life', 'finance')))]
c1only = [v for v in enum_rows if any(pk(v, s, o) and v['point_known'][f'{o}|all'] < -1e-12 for s, o in (('finance', 'daily_life'), ('daily_life', 'finance'))) and v not in c12]
E['cond1_point_pass_cond2_fail'] = summ(c1only)
E['cond1_point_pass_cond2_fail_by_source'] = {s: summ([v for v in enum_rows if pk(v, s, o) and v['point_known'][f'{o}|all'] < -1e-12]) for s, o in (('finance', 'daily_life'), ('daily_life', 'finance'))}
E['cond1_cond2_point_pass'] = [with_ci(v) for v in c12]
E['my_gate_pass'] = [with_ci(v) for v in enum_rows if any(v['pass_my'].values())]
E['codex_gate_pass'] = [with_ci(v) for v in enum_rows if any(v['pass_codex'].values())]
best = sorted(enum_rows, key=lambda v: -v['d_acc']['pooled'])[:5]
E['best_five_in_hindsight'] = [with_ci(v) for v in best]
E['count_gain_over_1pt_with_churn_cells_max_over_10pct'] = sum(1 for v in enum_rows if v['d_acc']['pooled'] > 0.01 and v['churn_cells_max_domain'] > 0.10)
E['count_gain_over_1pt_with_churn_cells_max_le_10pct'] = sum(1 for v in enum_rows if v['d_acc']['pooled'] > 0.01 and v['churn_cells_max_domain'] <= 0.10)
# 事后：不同“波动阈值”定义下，会放行多少、放行的里面有多少在四个领域有害（看到结果后加的，只作建议的依据）
def thr_row(L, key, T):
    A = [v for v in L if v[key] <= T + 1e-12]
    return dict(allowed=len(A), allowed_loss_over_1pt=sum(v['d_acc']['pooled'] < -0.01 for v in A), allowed_gain_over_1pt=sum(v['d_acc']['pooled'] > 0.01 for v in A),
                worst=r4(min((v['d_acc']['pooled'] for v in A), default=None)), of_cond1_cond2_point_pass_allowed=sum(1 for v in c12 if v[key] <= T + 1e-12))
E['threshold_table'] = {f'{key}<={T}': thr_row(enum_rows, key, T) for key, Ts in (('churn_cells_max_domain', (0.02, 0.05, 0.10, 0.20)), ('churn_calls', (0.01, 0.02, 0.05, 0.10)), ('churn_calls_max_domain', (0.02, 0.05, 0.10))) for T in Ts}
E['cond1_cond2_point_pass_churn'] = [dict(edit=v['edit'], churn_cells=r4(v['churn_cells']), churn_cells_max_domain=r4(v['churn_cells_max_domain']), churn_calls=r4(v['churn_calls']), churn_calls_max_domain=r4(v['churn_calls_max_domain']), d_acc_pooled=r4(v['d_acc']['pooled'])) for v in c12]
E['gainers_over_1pt'] = [dict(edit=v['edit'], d_acc={k: r4(x) for k, x in v['d_acc'].items()}, churn_cells_max_domain=r4(v['churn_cells_max_domain']), churn_calls=r4(v['churn_calls']), churn_calls_max_domain=r4(v['churn_calls_max_domain']),
                              point_known={k: r4(x) for k, x in v['point_known'].items()}) for v in sorted(enum_rows, key=lambda v: -v['d_acc']['pooled']) if v['d_acc']['pooled'] > 0.01]
(HERE / 'data/enumeration_other4_rows.json').write_text(json.dumps([dict(edit=v['edit'], d_acc={k: r4(x) for k, x in v['d_acc'].items()}, churn_cells=r4(v['churn_cells']), churn_cells_max_domain=r4(v['churn_cells_max_domain']),
    churn_calls=r4(v['churn_calls']), churn_calls_max_domain=r4(v['churn_calls_max_domain']), pass_my=v['pass_my'], pass_codex=v['pass_codex'], point_known={k: r4(x) for k, x in v['point_known'].items()}) for v in enum_rows]))
out['enumeration'] = E
(HERE / 'other4_eval.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
f = lambda r, k='acc': 'NA' if not r.get(k) else f"{r[k]['diff']:+.3f}[{r[k]['lo']:+.3f},{r[k]['hi']:+.3f}]"
print(json.dumps(out['call_vs_cell_answer']), out['tasks_with_runs']); print(json.dumps(out['baseline'], indent=0))
for cid, e in list(out['candidates'].items()) + list(out['probes'].items()) + ([('final_table', out['final_table'])] if 'final_table' in out else []):
    p = e['steps_8_14']
    print(f"{cid:30s} acc={e.get('accepted')} {e['verdict']:16s} pooled {f(p['pooled'])} rec {f(p['pooled'], 'recall')} mis {f(p['pooled'], 'minor_as_serious')} | " + ' '.join(f"{d[:3]} {f(p[d])}" for d in OTHER) + f" | all-steps pooled {f(e['all_steps']['pooled'])}")
print(out['cross_tab_unique_candidates'])

print('--- enumeration ---')
print(json.dumps({k: v for k, v in E.items() if not isinstance(v, list)}, indent=0))
for v in E['cond1_cond2_point_pass_churn']: print('C12', json.dumps(v))
for v in E['gainers_over_1pt']: print('GAIN', json.dumps(v))
for name in ('cond1_cond2_point_pass', 'my_gate_pass', 'codex_gate_pass', 'best_five_in_hindsight'):
    print(name)
    for v in E[name]:
        p = v['steps_8_14']
        print('  ', json.dumps(v['edit']), v['verdict'], 'pooled', f(p['pooled']), 'rec', f(p['pooled'], 'recall'), 'mis', f(p['pooled'], 'minor_as_serious'), '|', ' '.join(f"{d[:3]} {f(p[d])}" for d in OTHER), '| churn', v['churn_cells'], v['churn_cells_max_domain'], v['churn_calls'], 'my', v['pass_my'], 'codex', v['pass_codex'])
