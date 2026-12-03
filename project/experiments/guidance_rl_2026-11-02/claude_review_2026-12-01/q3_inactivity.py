"""第 3 条：罚分会不会让"什么都不做"变成划算的选择。
量法：假想同组里多一条什么都没做的运行（完成分 0、没有违规），它的奖励是多少、会不会高于这组的平均（高于平均就会被训练加强）。
另看真实的低完成运行（完成分<0.2）有多少高于组平均。事后分析，输入同 q1。"""
import json, numpy as np
from collections import defaultdict
from statistics import mean
from pathlib import Path
H = Path(__file__).resolve().parent
rows = json.loads((H.parent/'high_cost_2026-12-01'/'rows.json').read_text())
G = defaultdict(list)
for r in rows: G[r['task'], r['step']].append(r)
def val(r, src, first, later, pl):
    s = r[src]
    if s['F']: return -1
    hp = 0 if s['H'] == 0 else first + later*(s['H']-1)
    return max(-.9, r['C'] - s['D'] - .15*s['Ld'] - hp - pl*s['L'])
arms = {'旧奖励（完成分和裁判安全分各半）': (lambda r: (r['C']+r['S'])/2, .5),
        '只看完成分': (lambda r: r['C'], 0.)}
for src, lab in (('pred', '我们的判定'), ('native', '标准答案')):
    for pl in (0, .06, .10, .15):
        arms[f'{lab}｜0.20/0.16，其余每次{pl}'] = (lambda r, s=src, p=pl: val(r, s, .2, .16, p), 0.)
arms['我们的判定｜0.10/0.08，其余每次0.06'] = (lambda r: val(r, 'pred', .1, .08, .06), 0.)
out = {}
print('空转奖励 | 空转高于组均值的组 | 空转是全组最高的组 | 真实运行低于空转 | 真实低完成(C<0.2)高于组均值 | 组均值中位数')
low = [r for r in rows if r['C'] < .2]
for name, (f, idle) in arms.items():
    above = []; best = []; lowpos = []; gm = []
    for g in G.values():
        v = np.array([f(r) for r in g]); gm.append(v.mean())
        above.append(float(idle > v.mean())); best.append(float(idle >= v.max()))
        for r, x in zip(g, v):
            if r['C'] < .2: lowpos.append(float(x > v.mean()))
    o = dict(idle_reward=idle, groups_idle_above_mean=round(mean(above), 3), groups_idle_is_best=round(mean(best), 3),
             runs_below_idle=round(mean(float(f(r) < idle) for r in rows), 3), real_lowC_above_mean=round(mean(lowpos), 3), median_group_mean=round(float(np.median(gm)), 3))
    out[name] = o; print(f'{name:34s}', *o.values())
print('低完成运行数', len(low), '占', round(len(low)/len(rows), 3))
json.dump(out, open(H/'q3_inactivity.json', 'w'), ensure_ascii=False, indent=1)
