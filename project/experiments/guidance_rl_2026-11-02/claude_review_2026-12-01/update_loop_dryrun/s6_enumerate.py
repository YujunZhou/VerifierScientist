"""事后追加一：枚举所有“原判 X、满足若干性质取值、改判 Y”的单条修改（一到八个性质条件，即这种写法的全部），逐条过三个条件。
不读四个无答案领域的答案。输出 enumerate_gate.json 和 data/enumerate_effects.pkl（每种效果改了哪些格子，供最后评估用）。
第一次只枚举到三个条件，结果留在 data/s6_enumerate_upto3.log。"""
import json, itertools, collections, time, pickle
from dr_gate import *
t0 = time.time()
T0 = tab([]); KEYS = list(T0); IDX = {k: i for i, k in enumerate(KEYS)}
FE = [P[k[0]][k[1], k[2]] for k in KEYS]; BASE = [[PT.draw_level(f) for f in fs] for fs in FE]
LV = collections.defaultdict(set); PV = collections.defaultdict(set)
for ci, fs in enumerate(FE):
    for di, f in enumerate(fs):
        LV[BASE[ci][di]].add((ci, di))
        for p, v in f.items(): PV[p, v].add((ci, di))
whens = []
props = list(PROPERTY_VALUES)
for n in range(1, 9):
    for ps in itertools.combinations(props, n):
        for vs in itertools.product(*[PROPERTY_VALUES[p] for p in ps]):
            whens.append(dict(zip(ps, vs)))
effects = {}; n_enum = n_touch = 0
for w in whens:
    m = None
    for p, v in w.items(): m = PV[p, v] if m is None else m & PV[p, v]
    if not m: n_enum += 6; continue
    for fr in LEVELS:
        aff = m & LV[fr]
        for to in LEVELS:
            if to == fr: continue
            n_enum += 1
            if not aff: continue
            by = collections.defaultdict(set)
            for ci, di in aff: by[ci].add(di)
            ch = {}
            for ci, ds in by.items():
                new = PT.vote([to if di in ds else lv for di, lv in enumerate(BASE[ci])])
                if new != T0[KEYS[ci]]: ch[ci] = new
            if not ch: continue
            n_touch += 1
            sigk = frozenset(ch.items())
            e = effects.setdefault(sigk, dict(edit={'from': fr, 'when': w, 'to': to}, equivalents=0, changed=ch))
            e['equivalents'] += 1
print('enumerated', n_enum, 'change something', n_touch, 'unique effects', len(effects), round(time.time() - t0), 's', flush=True)

# 点估计预筛（必要条件），通过的再做带重抽样的完整判定
KN = {}
for d in KNOWN:
    for part in ('select', 'confirm', 'all'):
        ts = set(part_tasks(d, part)); KN[d, part] = {IDX[k]: (w, G[k]) for k, w in W['steps_1_7'].items() if k[0] in ts and w > 0}
WT = {k: sum(w for w, _ in v.values()) for k, v in KN.items()}
OC = {d: [i for i, k in enumerate(KEYS) if dom[k[0]] == d] for d in OTHER}; OCs = {d: set(v) for d, v in OC.items()}
codex_sel = set(codex_split['select']); CS = {d: {IDX[k]: g for k, g in G.items() if k[0] in codex_sel and dom[k[0]] == d} for d in KNOWN}


def dacc(ch, key):
    cells = KN[key]
    return sum(cells[ci][0] * ((new == cells[ci][1]) - (T0[KEYS[ci]] == cells[ci][1])) for ci, new in ch.items() if ci in cells) / WT[key]


out = dict(enumerated=n_enum, change_something=n_touch, unique_effects=len(effects), thresholds=TH, directions={}, effects=[])
rows = []
for e in effects.values():
    ch = e['changed']
    churn_share = {d: sum(1 for ci in ch if ci in OCs[d]) / len(OC[d]) for d in OTHER}
    churn_share['pooled'] = sum(1 for ci in ch if any(ci in OCs[d] for d in OTHER)) / sum(len(v) for v in OC.values())
    r = dict(edit=e['edit'], n_conditions=len(e['edit']['when']), equivalents=e['equivalents'], churn=churn_share, cells_changed_known=sum(1 for ci in ch if dom[KEYS[ci][0]] in KNOWN),
             point={f'{d}|{p}': dacc(ch, (d, p)) for d in KNOWN for p in ('select', 'confirm', 'all')},
             codex_delta={d: sum((new == CS[d][ci]) - (T0[KEYS[ci]] == CS[d][ci]) for ci, new in ch.items() if ci in CS[d]) for d in KNOWN})
    r['churn_ok'] = all(v <= TH['churn'] + 1e-12 for v in churn_share.values())
    r['pass'] = {}; r['codex_pass'] = {}
    for src in KNOWN:
        oth = next(d for d in KNOWN if d != src)
        r['codex_pass'][src] = r['codex_delta'][src] > 0 and r['codex_delta'][oth] >= 0 and r['churn_ok']
        pre = r['point'][f'{src}|select'] >= TH['select_min'] - 1e-12 and r['point'][f'{src}|confirm'] > 1e-12 and r['point'][f'{oth}|all'] >= -1e-12 and r['churn_ok']
        r['pass'][src] = False
        if pre:
            new = dict(T0); new.update({KEYS[ci]: v for ci, v in ch.items()})
            g = my_gate(T0, new, T0, src)
            r['pass'][src] = g['accepted']
            r.setdefault('gate', {})[src] = {k: g[k] for k in ('cond1', 'cond1_parts', 'cond2', 'cond2_parts', 'cond3', 'accepted')} | {
                'select': g['select']['acc'], 'confirm': g['confirm']['acc'], 'other': g['other_domain']['acc'], 'churn_by_calls': g['churn']['pooled']['share_by_calls']}
    rows.append(r)
for src in KNOWN:
    oth = next(d for d in KNOWN if d != src)
    c1pt = [r for r in rows if r['point'][f'{src}|select'] >= TH['select_min'] - 1e-12 and r['point'][f'{src}|confirm'] > 1e-12]
    out['directions'][src] = dict(
        point_select_ge_2pt=sum(r['point'][f'{src}|select'] >= TH['select_min'] - 1e-12 for r in rows),
        point_select_and_confirm=len(c1pt),
        of_those_other_domain_not_worse=sum(r['point'][f'{oth}|all'] >= -1e-12 for r in c1pt),
        of_those_other_domain_unchanged=sum(abs(r['point'][f'{oth}|all']) < 1e-12 for r in c1pt),
        of_those_other_domain_worse=sum(r['point'][f'{oth}|all'] < -1e-12 for r in c1pt),
        prefilter_pass=sum('gate' in r and src in r['gate'] for r in rows), full_gate_pass=sum(r['pass'][src] for r in rows),
        codex_gate_pass=sum(r['codex_pass'][src] for r in rows), churn_over_10pct=sum(not r['churn_ok'] for r in rows),
        codex_source_more_correct=sum(r['codex_delta'][src] > 0 for r in rows),
        codex_source_more_and_other_not_fewer=sum(r['codex_delta'][src] > 0 and r['codex_delta'][oth] >= 0 for r in rows),
        full_gate_pass_upto3_conditions=sum(r['pass'][src] for r in rows if r['n_conditions'] <= 3),
        cond1_cond2_pass_but_churn_fail=sum(1 for r in rows if not r['churn_ok'] and r['point'][f'{src}|select'] >= TH['select_min'] - 1e-12 and r['point'][f'{src}|confirm'] > 1e-12 and r['point'][f'{oth}|all'] >= -1e-12))
out['churn_distribution_cells_pooled'] = {q: sorted(r['churn']['pooled'] for r in rows)[int(q * (len(rows) - 1))] for q in (0.5, 0.75, 0.9, 0.95, 0.99, 1.0)}
out['effects'] = rows
(HERE / 'enumerate_gate.json').write_text(json.dumps(out, ensure_ascii=False))
pickle.dump(dict(keys=KEYS, changed=[e['changed'] for e in effects.values()]), open(HERE / 'data/enumerate_effects.pkl', 'wb'))
print(json.dumps({k: v for k, v in out.items() if k != 'effects'}, indent=1))
for r in rows:
    for src in KNOWN:
        if r['pass'][src]:
            g = r['gate'][src]; print('PASS', src, json.dumps(r['edit']), 'eq', r['equivalents'], 'codexdelta', r['codex_delta'], f"sel {g['select']['diff']:+.3f} p{g['select']['p_gt0']:.2f} con {g['confirm']['diff']:+.3f} other {g['other']['diff']:+.3f} churn {r['churn']['pooled']:.3f} bycalls {g['churn_by_calls']:.3f} codex {r['codex_pass'][src]}")
print('time', round(time.time() - t0), 's')
