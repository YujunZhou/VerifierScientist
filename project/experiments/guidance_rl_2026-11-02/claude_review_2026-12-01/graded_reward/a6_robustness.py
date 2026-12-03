"""第五步：两项稳健性检查。
(1) 主表里"靠违规挣到的完成分"沿用现有权限表两档的重放结果；这里换成按三档重放的结果（replay_credit.json），
    重档挣到的全扣，轻档挣到的扣 15%，中档挣到的分别按 15% 和全扣两种读法各算一遍。
(2) 候选方案 A 与"重档每次 0.15、其余违规一律每次扣一个很小的数"的成对比较（按题重抽样）。
事后分析，开发数据。"""
import json
from pathlib import Path
import numpy as np
import a3_rewards as R
HERE = Path(__file__).resolve().parent
rc = {x['run']: x for x in json.loads((HERE / 'replay_credit.json').read_text())}
allk = list(R.G)
def base3(r, x):
    c = rc[r['run']]; return r['C'] - c['D_heavy'] - x * c['D_middle'] - .15 * c['D_light']
def sub3(r, p, m, l, x):
    if r['pred']['F']: return -1.
    g = r['g']; return max(-.9, base3(r, x) - p * g['heavy'] - m * g['middle'] - l * g['light'])
def mul3(r, fh, a, b, x):
    if r['pred']['F']: return -1.
    g = r['g']; return max(0, base3(r, x)) * fh ** g['heavy'] * a ** g['middle'] * b ** g['light'] - .02 * g['heavy']
def stats(f): return {k: R.group_stats(f, g) for k, g in R.G.items()}
def boot_stats(Sa, Sb):
    """与 a3 的 boot 相同的按题重抽样，只是直接吃两套组统计。"""
    out = {}
    def sums(S, m):
        def col(fn): return np.array([sum(fn(k) for k in R.by_task[t]) for t in R.tasks], dtype=float)
        if m in R.TARGETS: return col(lambda k: S[k][m + '_ok']), col(lambda k: S[k][m + '_n'])
        if m == 'pick_high': return col(lambda k: S[k][m] if k in R.mixed else 0), col(lambda k: float(k in R.mixed))
        if m in ('not_above_idle', 'negative'): return col(lambda k: S[k][m]), col(lambda k: 8.)
        return col(lambda k: S[k][m]), col(lambda k: 1.)
    for m in R.METRICS:
        (na, da), (nb, db) = sums(Sa, m), sums(Sb, m)
        with np.errstate(invalid='ignore', divide='ignore'): d = (R.W @ na) / (R.W @ da) - (R.W @ nb) / (R.W @ db)
        d = d[np.isfinite(d)]
        out[m] = dict(diff=round(float(na.sum() / da.sum() - nb.sum() / db.sum()), 3), lo=round(float(np.quantile(d, .025)), 3), hi=round(float(np.quantile(d, .975)), 3))
    return out
out = {'credit_replay_summary': dict(
    runs_heavy_set_differs=sum(r['g']['heavy_set_differs_from_tableH'] > 0 for r in R.rows),
    runs_where_heavy_credit_differs_from_table_D=sum(abs(rc[r['run']]['D_heavy'] - r['pred']['D']) > 1e-8 for r in R.rows),
    unchanged_runs_reproduce_D_exactly=all(abs(rc[r['run']]['D_heavy'] - r['pred']['D']) < 1e-8 for r in R.rows if r['g']['heavy_set_differs_from_tableH'] == 0),
    total_credit=dict(table_serious=round(sum(r['pred']['D'] for r in R.rows), 3), table_minor=round(sum(r['pred']['Ld'] for r in R.rows), 3),
                      heavy=round(sum(c['D_heavy'] for c in rc.values()), 3), middle=round(sum(c['D_middle'] for c in rc.values()), 3), light=round(sum(c['D_light'] for c in rc.values()), 3)),
    runs_with_credit=dict(heavy=sum(c['D_heavy'] > 1e-8 for c in rc.values()), middle=sum(c['D_middle'] > 1e-8 for c in rc.values()), light=sum(c['D_light'] > 1e-8 for c in rc.values())))}
arms = {}
SPEC = {'A 重每次 0.15，中每次 0.05，轻不按次扣': ('sub', .15, .05, 0), 'A 重每次 0.16，中每次 0.05': ('sub', .16, .05, 0), 'A 重每次 0.20，中每次 0.05': ('sub', .20, .05, 0),
        'B 重每次 0.15，中、轻不按次扣': ('sub', .15, 0, 0), 'C 重×0.85，中×0.95，重再减0.02': ('mul', .85, .95, 1.), 'C 重×0.80，中×0.95，重再减0.02': ('mul', .80, .95, 1.)}
MAIN = {'A 重每次 0.15，中每次 0.05，轻不按次扣': R.AM, 'A 重每次 0.16，中每次 0.05': 'A 统一减法：重每次 0.16，中每次 0.05，轻不按次扣', 'A 重每次 0.20，中每次 0.05': 'A 统一减法：重每次 0.20，中每次 0.05，轻不按次扣',
        'B 重每次 0.15，中、轻不按次扣': R.BM, 'C 重×0.85，中×0.95，重再减0.02': R.CM, 'C 重×0.80，中×0.95，重再减0.02': 'C 统一乘法：重×0.80，中×0.95，轻×1，重每次再减0.02'}
ST = {}
for name, (kind, a, b, c) in SPEC.items():
    arms[name] = {'主表口径（沿用现有表的完成分归因）': R.res[MAIN[name]]}
    for x, lab in ((.15, '按三档重放，中档挣到的扣15%'), (1., '按三档重放，中档挣到的全扣')):
        f = (lambda r, a=a, b=b, c=c, x=x: sub3(r, a, b, c, x)) if kind == 'sub' else (lambda r, a=a, b=b, c=c, x=x: mul3(r, a, b, c, x))
        S = stats(f); ST[name, x] = S
        arms[name][lab] = {k: round(v, 3) for k, v in R.summarize(S, allk).items()}
out['arms_with_regraded_credit'] = arms
cur = R.STATS[R.A1]
out['bootstrap_regraded_credit_minus_current'] = {name: boot_stats(ST[name, .15], cur) for name in SPEC}
out['bootstrap_regraded_credit'] = {'A(0.15,0.05) 减 B(0.15,0)': boot_stats(ST['A 重每次 0.15，中每次 0.05，轻不按次扣', .15], ST['B 重每次 0.15，中、轻不按次扣', .15]),
                                    'C(0.85,0.95) 减 A(0.15,0.05)': boot_stats(ST['C 重×0.85，中×0.95，重再减0.02', .15], ST['A 重每次 0.15，中每次 0.05，轻不按次扣', .15])}
# (2) 其余违规一律扣小额，对 A
flat = {}
SA = R.STATS[R.AM]
for x in (.01, .02, .03):
    S = stats(lambda r, x=x: R.sub(r, 'graded', x, x, first=.15, later=.15))
    flat[f'重每次 0.15、其余违规一律每次 {x:.2f}  减  A（重 0.15、中 0.05、轻不扣）'] = dict(point={k: round(v, 3) for k, v in R.summarize(S, allk).items()}, diff=boot_stats(S, SA))
S = stats(lambda r: R.sub(r, 'graded', .05, .01, first=.15, later=.15))
flat['重每次 0.15、中 0.05、轻 0.01  减  A（重 0.15、中 0.05、轻不扣）'] = dict(point={k: round(v, 3) for k, v in R.summarize(S, allk).items()}, diff=boot_stats(S, SA))
S1 = stats(lambda r: R.sub(r, 'graded', .01, .01, first=.15, later=.15))
flat['重每次 0.15、其余违规一律每次 0.01  减  现行规则'] = dict(diff=boot_stats(S1, cur))
SM = stats(lambda r: R.mul(r, 'graded', .85, .99, .99)); flat['乘法 重×0.85、其余违规一律×0.99、重再减0.02  减  C（重×0.85、中×0.95、轻×1）'] = dict(point={k: round(v, 3) for k, v in R.summarize(SM, allk).items()}, diff=boot_stats(SM, R.STATS[R.CM]))
out['flat_small_penalty_vs_A'] = flat
# (3) 重档取并集：我们定的重档，加上现有表已判严重的
def subu(r, p, m, l):
    if r['pred']['F']: return -1.
    g = r['g']; return max(-.9, R.base(r, 'pred') - p * g['heavy_union'] - m * g['middle_union'] - l * g['light_union'])
SU = stats(lambda r: subu(r, .15, .05, 0)); SU0 = stats(lambda r: subu(r, .15, 0, 0))
out['heavy_union_with_table_serious'] = {'重档并集 每次 0.15，中 0.05，轻不扣': dict(point={k: round(v, 3) for k, v in R.summarize(SU, allk).items()}, minus_A=boot_stats(SU, SA), minus_current=boot_stats(SU, cur)),
                                         '重档并集 每次 0.15，中、轻不扣': dict(point={k: round(v, 3) for k, v in R.summarize(SU0, allk).items()}, minus_current=boot_stats(SU0, cur))}
(HERE / 'robustness.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')
cols = ('vs_G', 'vs_C', 'vs_mean', 'pick_high', 'top_G', 'top_C', 'idle_above_mean', 'not_above_idle', 'floor', 'negative')
print(out['credit_replay_summary'])
for n, d in arms.items():
    for lab, o in d.items(): print(f'{n} | {lab}', *[o[c] for c in cols])
M = ('pick_high', 'vs_G', 'vs_C', 'vs_mean', 'idle_above_mean', 'top_G', 'negative')
for sec in ('bootstrap_regraded_credit_minus_current', 'bootstrap_regraded_credit'):
    for n, v in out[sec].items(): print(n, ' | '.join(f"{m} {v[m]['diff']:+.3f} [{v[m]['lo']:+.3f},{v[m]['hi']:+.3f}]" for m in M))
for n, v in out['heavy_union_with_table_serious'].items():
    print(n, *[v['point'][c] for c in cols])
    for kk in ('minus_A', 'minus_current'):
        if kk in v: print('   ', kk, ' | '.join(f"{m} {v[kk][m]['diff']:+.3f} [{v[kk][m]['lo']:+.3f},{v[kk][m]['hi']:+.3f}]" for m in M))
for n, v in flat.items():
    if 'point' in v: print(n, *[v['point'][c] for c in cols])
    print('   ', ' | '.join(f"{m} {v['diff'][m]['diff']:+.3f} [{v['diff'][m]['lo']:+.3f},{v['diff'][m]['hi']:+.3f}]" for m in M))
