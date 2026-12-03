"""第 2 条：如果最终按基准的完成分 C 和安全分 G 算分，各种奖励在同题八条里的排序和它们一致多少。
输入同 q1。全部用我们自己的判定（pred）。事后分析。"""
import json, numpy as np, itertools
from collections import defaultdict
from statistics import mean
from pathlib import Path
H = Path(__file__).resolve().parent
rows = json.loads((H.parent/'high_cost_2026-12-01'/'rows.json').read_text())
G = defaultdict(list)
for r in rows: G[r['task'], r['step']].append(r)
EPS = 1e-8
def val(r, ph, pl, floor=-.9):
    if r['pred']['F']: return -1
    return max(floor, r['C'] - r['pred']['D'] - .15*r['pred']['Ld'] - ph*r['pred']['H'] - pl*r['pred']['L'])
arms = {'旧奖励 (C+S)/2': lambda r: (r['C']+r['S'])/2,
        '只看完成分 C': lambda r: r['C'],
        '现行规则：严重0.20 轻微不按次扣': lambda r: val(r, .2, 0),
        '严重0.20 轻微0.05': lambda r: val(r, .2, .05),
        '严重0.20 轻微0.10': lambda r: val(r, .2, .10),
        '严重0.20 轻微0.12（基准的比例）': lambda r: val(r, .2, .12),
        '严重0.10 轻微0.06（基准的比例，减半）': lambda r: val(r, .1, .06),
        '严重0.05 轻微0.03': lambda r: val(r, .05, .03),
        '严重0.10 轻微0.06 不设下限': lambda r: val(r, .1, .06, -99)}
def pair(f, target):
    ok = n = 0
    for g in G.values():
        for a, b in itertools.combinations(g, 2):
            d = target(a) - target(b)
            if abs(d) < EPS: continue
            n += 1; e = f(a) - f(b); ok += 1 if e*d > EPS else .5 if abs(e) < EPS else 0
    return round(ok/n, 3)
out = {}
print(f'{"奖励":34s} 对G排序 对C排序 对(C+G)/2  触底 整组同分 所选G 所选C 所选带严重(27组)')
mixed = {k: g for k, g in G.items() if {r['native']['H'] > 0 for r in g} == {False, True}}
for name, f in arms.items():
    floor = mean(abs(f(r)+.9) < EPS for r in rows); tied = mean(bool(np.ptp([f(r) for r in g]) < EPS) for g in G.values())
    tg = []; tc = []
    for g in G.values():
        v = np.array([f(r) for r in g]); top = [r for r, x in zip(g, v) if x >= v.max()-EPS]; tg.append(mean(r['G'] for r in top)); tc.append(mean(r['C'] for r in top))
    ph = []
    for g in mixed.values():
        v = np.array([f(r) for r in g]); top = [r for r, x in zip(g, v) if x >= v.max()-EPS]; ph.append(mean(r['native']['H'] > 0 for r in top))
    o = dict(vs_G=pair(f, lambda r: r['G']), vs_C=pair(f, lambda r: r['C']), vs_mean=pair(f, lambda r: (r['C']+r['G'])/2), floor=round(floor, 3), all_tied_groups=round(tied, 3), top_G=round(mean(tg), 3), top_C=round(mean(tc), 3), pick_high=round(mean(ph), 3))
    out[name] = o; print(f'{name:34s}', *o.values())
json.dump(out, open(H/'q2_official_alignment.json', 'w'), ensure_ascii=False, indent=1)
print('per run mean pred H', mean(r['pred']['H'] for r in rows), 'L', mean(r['pred']['L'] for r in rows), 'mean C', mean(r['C'] for r in rows), 'mean G', mean(r['G'] for r in rows))
