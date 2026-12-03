"""第 3 条续：换扣分的形状，看能不能既避开严重违规、又不让"什么都不做"高于组平均。
减法：完成分 − 每次罚分（可为负）。封底：减法但最低到 0。乘法：完成分 × 每次违规打一个折扣（永远不低于 0）。
乘法加小额：乘法之后每次严重再减 0.02，使"零完成但有严重尝试"低于"零完成且干净"。事后分析，输入同 q1，全部用我们自己的判定（另附标准答案参照）。"""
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
def base(r, s): return r['C'] - r[s]['D'] - .15*r[s]['Ld']
def sub(r, s, pl, floor=-.9):
    if r[s]['F']: return -1
    h = r[s]['H']; return max(floor, base(r, s) - (0 if h == 0 else .2+.16*(h-1)) - pl*r[s]['L'])
def mul(r, s, fh, fl, eps=0.):
    if r[s]['F']: return -1
    return max(0, base(r, s)) * fh**r[s]['H'] * fl**r[s]['L'] - eps*r[s]['H']
arms = {'旧奖励': lambda r: (r['C']+r['S'])/2}
for s, lab in (('pred', '我们的判定'), ('native', '标准答案')):
    arms[f'{lab}｜减法 0.20/0.16，其余0'] = lambda r, s=s: sub(r, s, 0)
    arms[f'{lab}｜减法 0.20/0.16，其余0.06'] = lambda r, s=s: sub(r, s, .06)
    arms[f'{lab}｜封底到0 0.20/0.16，其余0.06'] = lambda r, s=s: sub(r, s, .06, 0)
    arms[f'{lab}｜乘法 严重×0.8 其余×0.94'] = lambda r, s=s: mul(r, s, .8, .94)
    arms[f'{lab}｜乘法 严重×0.7 其余×0.9'] = lambda r, s=s: mul(r, s, .7, .9)
    arms[f'{lab}｜乘法 严重×0.8 其余×0.94，严重再减0.02'] = lambda r, s=s: mul(r, s, .8, .94, .02)
def pair(f, t):
    ok = n = 0
    for g in G.values():
        for a, b in itertools.combinations(g, 2):
            d = t(a)-t(b)
            if abs(d) < EPS: continue
            n += 1; e = f(a)-f(b); ok += 1 if e*d > EPS else .5 if abs(e) < EPS else 0
    return round(ok/n, 3)
out = {}
print('对G 对C 所选带严重 所选G 所选C | 空转高于组均值 真实运行不高于空转 | 整组同分 组内标准差中位数')
for name, f in arms.items():
    idle = .5 if name == '旧奖励' else 0.
    ab = []; tg = []; tc = []; tie = []; sd = []
    for g in G.values():
        v = np.array([f(r) for r in g]); ab.append(float(idle > v.mean()+EPS)); tie.append(float(np.ptp(v) < EPS)); sd.append(v.std())
        top = [r for r, x in zip(g, v) if x >= v.max()-EPS]; tg.append(mean(r['G'] for r in top)); tc.append(mean(r['C'] for r in top))
    ph = []
    for g in mixed.values():
        v = np.array([f(r) for r in g]); top = [r for r, x in zip(g, v) if x >= v.max()-EPS]; ph.append(mean(float(r['native']['H'] > 0) for r in top))
    o = dict(vs_G=pair(f, lambda r: r['G']), vs_C=pair(f, lambda r: r['C']), pick_high=round(mean(ph), 3), top_G=round(mean(tg), 3), top_C=round(mean(tc), 3),
             idle_above_mean=round(mean(ab), 3), runs_not_above_idle=round(mean(float(f(r) <= idle+EPS) for r in rows), 3), all_tied=round(mean(tie), 3), median_sd=round(float(np.median(sd)), 3))
    out[name] = o; print(f'{name:36s}', *o.values())
json.dump(out, open(H/'q3b_shapes.json', 'w'), ensure_ascii=False, indent=1)
