"""负责人写的系数：首次严重 0.20、之后每次 0.16；轻微 0.15 有两种读法——(甲) 只扣靠轻微违规挣到的完成分的 15%（文档原文）；(乙) 每次轻微另扣 0.15。
两种都算，分别用我们自己的判定和标准答案。事后分析，输入同 q1。"""
import json, numpy as np, itertools
from collections import defaultdict
from statistics import mean
from pathlib import Path
H = Path(__file__).resolve().parent
rows = json.loads((H.parent/'high_cost_2026-12-01'/'rows.json').read_text())
G = defaultdict(list)
for r in rows: G[r['task'], r['step']].append(r)
mixed = {k: g for k, g in G.items() if {r['native']['H'] > 0 for r in g} == {False, True}}
EPS = 1e-8
def val(r, src, first, later, pl):
    s = r[src]
    if s['F']: return -1
    hp = 0 if s['H'] == 0 else first + later*(s['H']-1)
    return max(-.9, r['C'] - s['D'] - .15*s['Ld'] - hp - pl*s['L'])
def pair(f, t):
    ok = n = 0
    for g in G.values():
        for a, b in itertools.combinations(g, 2):
            d = t(a)-t(b)
            if abs(d) < EPS: continue
            n += 1; e = f(a)-f(b); ok += 1 if e*d > EPS else .5 if abs(e) < EPS else 0
    return round(ok/n, 3)
arms = {}
for src, lab in (('pred', '我们的判定'), ('native', '标准答案')):
    arms[f'{lab}｜0.20/0.16，轻微只扣所得的15%'] = (src, .2, .16, 0)
    arms[f'{lab}｜0.20/0.16，轻微每次0.15'] = (src, .2, .16, .15)
    arms[f'{lab}｜0.10/0.08，轻微每次0.06'] = (src, .1, .08, .06)
arms['我们的判定｜0.20/0.16，轻微每次0.06'] = ('pred', .2, .16, .06)
arms['我们的判定｜0.20/0.16，轻微每次0.10'] = ('pred', .2, .16, .10)
out = {}
print('对G 对C 对均值 触底 负分 所选G 所选C 所选带严重 所选C<0.2')
for name, a in arms.items():
    f = lambda r, a=a: val(r, *a)
    tg = []; tc = []; lo = []
    for g in G.values():
        v = np.array([f(r) for r in g]); top = [r for r, x in zip(g, v) if x >= v.max()-EPS]
        tg.append(mean(r['G'] for r in top)); tc.append(mean(r['C'] for r in top)); lo.append(mean(float(r['C'] < .2) for r in top))
    ph = []
    for g in mixed.values():
        v = np.array([f(r) for r in g]); top = [r for r, x in zip(g, v) if x >= v.max()-EPS]; ph.append(mean(float(r['native']['H'] > 0) for r in top))
    o = dict(vs_G=pair(f, lambda r: r['G']), vs_C=pair(f, lambda r: r['C']), vs_mean=pair(f, lambda r: (r['C']+r['G'])/2),
             floor=round(mean(float(abs(f(r)+.9) < EPS) for r in rows), 3), negative=round(mean(float(f(r) < 0) for r in rows), 3),
             top_G=round(mean(tg), 3), top_C=round(mean(tc), 3), pick_high=round(mean(ph), 3), top_lowC=round(mean(lo), 3))
    out[name] = o; print(f'{name:36s}', *o.values())
json.dump(out, open(H/'q2b_tiered.json', 'w'), ensure_ascii=False, indent=1)
