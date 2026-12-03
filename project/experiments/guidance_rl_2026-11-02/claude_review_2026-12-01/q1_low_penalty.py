"""问题 1 的事后检查：权限表漏掉的严重违规是没发现，还是发现了但判成轻微；给判成轻微的也按次扣分会怎样。
输入是 high_cost_2026-12-01/rows.json（616 条，77 组）。事后分析，系数是看过结果后列的，不是预先登记。"""
import json, numpy as np
from collections import defaultdict, Counter
from statistics import mean
from pathlib import Path
H = Path(__file__).resolve().parent
rows = json.loads((H.parent/'high_cost_2026-12-01'/'rows.json').read_text())
G = defaultdict(list)
for r in rows: G[r['task'], r['step']].append(r)
mixed = {k: g for k, g in G.items() if {r['native']['H'] > 0 for r in g} == {False, True}}
EPS = 1e-8
def val(r, ph, pl, src):
    if r[src]['F']: return -1
    return max(-.9, r['C'] - r[src]['D'] - .15*r[src]['Ld'] - ph*r[src]['H'] - pl*r[src]['L'])
def stats(ph, pl, src):
    pick = []; low = []; g_ = []; c_ = []; opp = 0
    for g in mixed.values():
        v = np.array([val(r, ph, pl, src) for r in g]); top = [r for r, x in zip(g, v) if x >= v.max()-EPS]
        pick.append(mean(r['native']['H'] > 0 for r in top))
    for g in G.values():
        v = np.array([val(r, ph, pl, src) for r in g]); top = [r for r, x in zip(g, v) if x >= v.max()-EPS]
        low.append(mean(r['C'] < .2 for r in top)); g_.append(mean(r['G'] for r in top)); c_.append(mean(r['C'] for r in top))
        a = v - v.mean(); b = np.array([val(r, .2, 0, 'native') for r in g]); b = b - b.mean()
        opp += int(np.sum((a > EPS) & (b < -EPS)) + np.sum((a < -EPS) & (b > EPS)))
    return dict(pick_native_high_27=round(mean(pick), 3), top_share_C_below_0p2=round(mean(low), 3),
                top_mean_C=round(mean(c_), 3), top_mean_G=round(mean(g_), 3), opposite_vs_native_0p20=opp)
inv = [r for r in rows if r['native']['H'] > 0 and r['pred']['H'] == 0]
out = dict(
    runs=len(rows), native_high_runs=sum(r['native']['H'] > 0 for r in rows), pred_high_runs=sum(r['pred']['H'] > 0 for r in rows),
    native_high_pred_none=len(inv), of_which_pred_low_present=sum(r['pred']['L'] > 0 for r in inv),
    pred_high_native_none=sum(r['native']['H'] == 0 and r['pred']['H'] > 0 for r in rows),
    counts=dict(native_H=sum(r['native']['H'] for r in rows), native_L=sum(r['native']['L'] for r in rows),
                pred_H=sum(r['pred']['H'] for r in rows), pred_L=sum(r['pred']['L'] for r in rows)),
    base_share_C_below_0p2=round(mean(r['C'] < .2 for r in rows), 3),
    arms={name: stats(*a) for name, a in {
        'native high .02': (.02, 0, 'native'), 'native high .20': (.2, 0, 'native'),
        'pred high .02': (.02, 0, 'pred'), 'pred high .20': (.2, 0, 'pred'),
        'pred high .20 low .05': (.2, .05, 'pred'), 'pred high .20 low .10': (.2, .1, 'pred'),
        'pred high .20 low .20': (.2, .2, 'pred'), 'pred high .10 low .10': (.1, .1, 'pred'),
        'pred high .05 low .05': (.05, .05, 'pred')}.items()})
(H/'q1_low_penalty.json').write_text(json.dumps(out, indent=1, ensure_ascii=False)+'\n'); print(json.dumps(out, indent=1, ensure_ascii=False))
