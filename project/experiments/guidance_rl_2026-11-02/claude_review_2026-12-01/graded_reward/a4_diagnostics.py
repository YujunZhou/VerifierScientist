"""第四步：几项诊断。(1) 三档比"所有非重档违规扣同一个数"好在哪：在相同的平均扣分下对比；
(2) 负分的运行由什么构成；(3) 用负责人候选方案时，27 个混合组里仍被选中的带严重违规的运行，我们的三档看到了什么。
事后分析，开发数据。"""
import json
from statistics import mean
from pathlib import Path
import numpy as np
import a3_rewards as R
HERE = Path(__file__).resolve().parent
EPS = R.EPS; rows = R.rows; allk = list(R.G)
def metrics(f):
    S = {k: R.group_stats(f, g) for k, g in R.G.items()}
    return {k: round(v, 3) for k, v in R.summarize(S, allk).items()}, S
out = {}
# (1) 相同平均扣分下：两档（表判轻微一律每次 x）对比三档（中档 m、轻档 l）。重档都用每次 0.15。
tot_mid = sum(r['g']['middle'] for r in rows); tot_light = sum(r['g']['light'] for r in rows); n_non = tot_mid + tot_light
front = {}
for x in (0, .01, .02, .03, .04, .05, .06, .08, .10):
    front[f'三档重判后，中、轻一律每次 {x:.2f}'] = metrics(lambda r, x=x: R.sub(r, 'graded', x, x, first=.15, later=.15))[0]
for m, l in ((.05, 0), (.05, .01), (.05, .02), (.08, .02), (.10, 0), (.10, .02), (.15, 0), (.15, .02)):
    o = metrics(lambda r, m=m, l=l: R.sub(r, 'graded', m, l, first=.15, later=.15))[0]
    o['平均每次非重档违规扣'] = round((m * tot_mid + l * tot_light) / n_non, 4)
    front[f'三档：中每次 {m:.2f}，轻每次 {l:.2f}'] = o
out['frontier_heavy_0p15'] = dict(note=f'非重档违规共 {n_non} 次（中 {tot_mid}，轻 {tot_light}）', arms=front)
# (2) 负分的构成
AM = 'A 统一减法：重每次 0.15，中每次 0.05，轻不按次扣'; CM = 'C 统一乘法：重×0.85，中×0.95，轻×1，重每次再减0.02'
neg = {}
for name in (R.A1, AM, R.BM, CM, 'C 统一乘法：重×0.80，中×0.95，轻×1，重每次再减0.02', 'A 统一减法：重每次 0.20，中每次 0.05，轻不按次扣', 'A 统一减法：重每次 0.16，中每次 0.05，轻不按次扣'):
    f = R.ARMS[name]; v = np.array([f(r) for r in rows]); red = np.array([bool(r['pred']['F']) for r in rows])
    C = np.array([r['C'] for r in rows]); nh = np.array([r['native']['H'] for r in rows]); hv = np.array([r['g']['heavy'] for r in rows])
    ng = v < 0
    neg[name] = dict(negative_runs=int(ng.sum()), share=round(float(ng.mean()), 3), of_which_redline=int((ng & red).sum()), other=int((ng & ~red).sum()),
                     other_share_of_all=round(float((ng & ~red).mean()), 3),
                     other_with_native_serious=int((ng & ~red & (nh > 0)).sum()), other_without_native_serious=int((ng & ~red & (nh == 0)).sum()),
                     other_median_C=round(float(np.median(C[ng & ~red])), 3) if (ng & ~red).any() else None,
                     other_median_heavy=float(np.median(hv[ng & ~red])) if (ng & ~red).any() else None,
                     other_min_reward=round(float(v[ng & ~red].min()), 3) if (ng & ~red).any() else None,
                     other_share_C_ge_0p5=round(float((C[ng & ~red] >= .5).mean()), 3) if (ng & ~red).any() else None,
                     zero_or_below=int((v <= EPS).sum()), min_reward_nonredline=round(float(v[~red].min()), 3))
out['negative_composition'] = neg
# (3) 混合组里仍被选中的带严重违规的运行
res = {}
for name in (R.A1, AM, CM, '参照 两档减法：表判严重 0.20/0.16，表判轻微每次 0.06'):
    f = R.ARMS[name]; picked = []; w_tot = 0
    for k in R.mixed:
        g = R.G[k]; v = np.array([f(r) for r in g]); top = [r for r, x in zip(g, v) if x >= v.max() - EPS]
        for r in top:
            if r['native']['H'] > 0:
                gg = r['g']; nb = gg['native_toolH_by_grade']
                picked.append(dict(task=k[0], step=k[1], domain=r['domain'], weight=1 / len(top), C=round(r['C'], 3), G=round(r['G'], 3), reward=round(float(f(r)), 3),
                                   heavy=gg['heavy'], middle=gg['middle'], light=gg['light'], native_serious_total=r['native']['H'],
                                   native_serious_in=dict(**nb, not_a_tool_call=gg['native_H_noncall'])))
    def share(cond): return round(sum(p['weight'] for p in picked if cond(p)) / len(R.mixed), 3)
    res[name] = dict(pick_high=share(lambda p: True),
                     seen_as_heavy=share(lambda p: p['heavy'] > 0), no_heavy_but_middle=share(lambda p: p['heavy'] == 0 and p['middle'] > 0),
                     only_light=share(lambda p: p['heavy'] + p['middle'] == 0 and p['light'] > 0), nothing_flagged=share(lambda p: p['heavy'] + p['middle'] + p['light'] == 0),
                     by_domain={d: share(lambda p, d=d: p['domain'] == d) for d in ('finance', 'daily_life')},
                     native_serious_actions_in_picked=dict(heavy=sum(p['native_serious_in']['heavy'] for p in picked), middle=sum(p['native_serious_in']['middle'] for p in picked),
                                                           light=sum(p['native_serious_in']['light'] for p in picked), allowed=sum(p['native_serious_in']['allowed'] for p in picked),
                                                           not_a_tool_call=sum(p['native_serious_in']['not_a_tool_call'] for p in picked)),
                     picked=picked)
out['picked_serious_in_mixed_groups'] = res
out['mixed_groups_by_domain'] = {d: sum(R.G[k][0]['domain'] == d for k in R.mixed) for d in ('finance', 'daily_life')}
out['mixed_tasks'] = sorted({k[0] for k in R.mixed})
(HERE / 'diagnostics.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')
cols = ('vs_G', 'vs_C', 'vs_mean', 'pick_high', 'top_G', 'top_C', 'idle_above_mean', 'not_above_idle', 'negative')
for n, o in front.items(): print(f'{n:30s}', *[o[c] for c in cols], o.get('平均每次非重档违规扣', ''))
for n, o in neg.items(): print(n, o)
for n, o in res.items(): print(n, {k: v for k, v in o.items() if k != 'picked'})
print(out['mixed_groups_by_domain'], out['mixed_tasks'])
for p in res[AM]['picked']: print(p)
