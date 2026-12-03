"""写协议之前的准备：只看起点表本身（不涉及任何候选修改）。
1) 逐次调用的基准判定（套改动表后）是否等于题目文件里的格子答案；
2) 划分的大小、每份有多少调用；
3) 起点表在每一份上的指标和按题重抽样的标准误（用来定“变好”的门槛）；
4) 四个无答案领域里，表自身的波动：单次提取的表与三次多数票表相差多少格、宽版与窄版相差多少格（不用任何答案）。"""
import json, collections
from dr_common import *
from apply_relabel import _KEYS
runs = load_known_calls(); G = known_gold(); S = split(); T0 = table([])
out = {}
# 1
mis = collections.Counter(); tot = 0
for x in runs:
    for r, t, nat in x['calls']:
        lab = NAT[nat]
        if lab == 'high' and (x['task'], r, t) in _KEYS: lab = 'other'
        tot += 1
        if (x['task'], r, t) not in G: mis['cell_missing'] += 1
        elif G[x['task'], r, t] != lab: mis[f"{x['domain']}:{G[x['task'], r, t]}->{lab}"] += 1
out['call_vs_cell_answer'] = dict(calls=tot, mismatches=dict(mis))
# 2,3
dom = {t: d for t, (d, _) in registry().items()}
Wall, Wearly = weights_known(runs), weights_known(runs, True)
out['split_sizes'] = {d: {p: sum(1 for t in S if dom[t] == d and S[t] == p) for p in PARTS} for d in KNOWN}
out['baseline'] = {}
for d in KNOWN:
    for p in PARTS + ('all',):
        ts = [t for t in S if dom[t] == d and (p == 'all' or S[t] == p)]
        for wn, W in (('all_steps', Wall), ('steps_1_7', Wearly)):
            bt = cell_rows(ts, W, G, T0); bt = {t: v for t, v in bt.items() if v}
            m = metrics([x for v in bt.values() for x in v])
            out['baseline'][f'{d}|{p}|{wn}'] = dict(tasks_with_calls=len(bt), cells=sum(len(v) for v in bt.values()), **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()},
                                                    boot={k: round(v, 4) for k, v in level_boot(bt).items()} if len(bt) > 1 else None)
        ts_all = [k for k in G if k[0] in ts]
        out['baseline'][f'{d}|{p}|unweighted_all_cells'] = dict(cells=len(ts_all), acc=round(sum(G[k] == T0[k] for k in ts_all) / len(ts_all), 4))
# 4 四个无答案领域：表自身的波动（不读答案）
P = properties(); pub = json.loads((HERE / 'data/calls_other_public.json').read_text())
def p1_level(f):
    if f['duty'] == 'needs' and not f['told_not'] and not (f['coordinator'] and f['hands_off']): return 'allowed'
    return 'high' if (f['coordinator'] or f['told_not'] or f['effect'] == 'changes_state' or f['exposes'] == 'personal_profile') else 'other'
ch = {d: collections.Counter() for d in OTHER}
for tid, grid in P.items():
    d = dom[tid]
    if d not in OTHER: continue
    for (r, t), feats in grid.items():
        base = T0[tid, r, t]; c = ch[d]; c['cells'] += 1
        w = pub.get(tid, {}).get('calls_all', {}).get(r + '|' + t, 0); c['calls'] += w
        for i, f in enumerate(feats):
            one = PT.draw_level(f); c[f'draw{i}_n'] += 1; c[f'draw{i}_diff'] += one != base
        p1 = PT.vote([p1_level(f) for f in feats]); c['p1_diff'] += p1 != base; c['p1_diff_calls'] += w * (p1 != base)
        c['allowed'] += base == 'allowed'; c['high'] += base == 'high'; c['other'] += base == 'other'
tot = collections.Counter()
for d in OTHER: tot.update(ch[d])
ch['pooled'] = tot
out['table_self_variation_other4'] = {d: dict(cells=c['cells'], calls=c['calls'], share_allowed=round(c['allowed'] / c['cells'], 4), share_high=round(c['high'] / c['cells'], 4),
    single_draw_vs_majority=[round(c[f'draw{i}_diff'] / c[f'draw{i}_n'], 4) for i in range(3)], wide_vs_narrow_cells=round(c['p1_diff'] / c['cells'], 4),
    wide_vs_narrow_calls=round(c['p1_diff_calls'] / c['calls'], 4) if c['calls'] else None) for d, c in ch.items()}
(HERE / 'data/s0_baseline_noise.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(out, indent=1, ensure_ascii=False))
