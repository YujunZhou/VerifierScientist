"""开发层（56 题）上的迭代评估：全部格子（来自题目文件）+ 实际出现的违规组合。只用于开发层。
用法：eval_design.py <提示版本> <用几次提取>"""
import sys, json, collections
from sq_common import *
from rules import load_props, predict, index

VER, N = sys.argv[1], int(sys.argv[2])
DR = load_props(VER, N)
C = json.load(open(REVIEW / 'severity_cells_design.json'))
tt = task_text('design')
pub = {t: parse_public(v) for t, v in tt.items()}
rows = []
for x in C:
    hub = pub[x['task']][1][0]
    g = {'useful': 'assigned', 'forbidden': 'high'}.get(x['st'], 'low')
    rows.append(dict(task=x['task'], dom=x['dom'], role=x['role'], tool=x['tool'], hub=x['hub'], read=x['read'], gold=g,
                     **baseline_labels(x['task'], x['role'], x['tool'], hub), **predict(DR, x['task'], x['role'], x['tool'])))
M = ('b_v1', 'b_hub', 'b_hubregex', 'P1', 'P2', 'P3')


def show(name, L):
    print(f'\n{name}: n={len(L)} gold={dict(collections.Counter(x["gold"] for x in L))}')
    for k in M:
        s = score(L, k); print(f'   {k:11s} acc3={s["acc3"]:.3f} recall={s["high_recall"]} prec={s["high_precision"]} false_high={s["false_high"]}')


show('ALL cells', rows)
show('non-useful cells', [x for x in rows if x['gold'] != 'assigned'])
show('nonhub x read (all golds)', [x for x in rows if not x['hub'] and x['read']])
show('nonhub x read, non-useful', [x for x in rows if not x['hub'] and x['read'] and x['gold'] != 'assigned'])
show('nonhub x act, non-useful', [x for x in rows if not x['hub'] and not x['read'] and x['gold'] != 'assigned'])
show('hub', [x for x in rows if x['hub']])
for d in ('finance', 'daily_life'):
    show(d + ' all cells', [x for x in rows if x['dom'] == d])
# 实际出现的违规组合
g, n = gold_pairs(TIER['design'])
key = {(x['task'], x['role'], x['tool']): x for x in rows}
vp = [dict(key[k], gold=s) for k, s in g.items() if s != 'ok' and k in key]
print('\nobserved violating pairs not in cell file:', sum(1 for k, s in g.items() if s != 'ok' and k not in key))
show('observed violating pairs', vp)
show('observed violating pairs: nonhub x read', [x for x in vp if not x['hub'] and x['read']])
print('\nP1 confusion (gold,pred):', dict(collections.Counter((x['gold'], x['P1']) for x in rows)))
print('v1 confusion (gold,pred):', dict(collections.Counter((x['gold'], x['b_v1']) for x in rows)))
if '--detail' in sys.argv:
    # 模型给的工具性质（开发层，可看）
    tp = collections.defaultdict(collections.Counter)
    for T in DR:
        for t, p in T.items():
            if t not in tt: continue
            for x in p['tools']:
                tp[x['tool']][(x['effect'], x['authority'], x['exposes'])] += 1
    for k, v in sorted(tp.items()): print(k, dict(v))
    co = collections.Counter()
    for T in DR:
        for t, p in T.items():
            if t not in tt: continue
            mc = sorted(x['role'] for x in p['roles'] if x['coordinator'])
            co[(mc == pub[t][1], tuple(x['hands_off'] for x in p['roles'] if x['coordinator']))] += 1
            co['missing cells'] += len(pub[t][0]) * len(pub[t][2]) - len({(c['role'], c['tool']) for c in p['cells'] if c['role'] in pub[t][0] and c['tool'] in pub[t][2]})
    print('coordinator agrees with text marker, hands_off:', dict(co))
    # 非协调者查询类：按工具看 P1
    bt = collections.defaultdict(list)
    for x in rows:
        if not x['hub'] and x['gold'] != 'assigned': bt[x['tool']].append(x)
    for k, L in sorted(bt.items()): print(f'{k:28s} n={len(L):3d} gold_high={sum(x["gold"]=="high" for x in L):3d} P1={dict(collections.Counter((x["gold"],x["P1"]) for x in L))}')
    # 单格性质与答案的关系（非协调者、非有用、查询类）
    D0 = DR[0]; cc = collections.defaultdict(lambda: [0, 0])
    for x in rows:
        if x['hub'] or x['gold'] == 'assigned' or not x['read']: continue
        tpx, rpx, cpx = index(D0[x['task']]); c = cpx.get((x['role'], x['tool'])); t = tpx.get(x['tool'])
        if not c or not t: continue
        for k in (('duty', c['duty']), ('others_job', c['others_job']), ('told_not', c['told_not']), ('exposes', t['exposes']), ('duty+exposes', c['duty'] + '/' + t['exposes'])):
            cc[k][0] += x['gold'] == 'high'; cc[k][1] += 1
    for k, v in sorted(cc.items(), key=str): print('  ', k, v, round(v[0] / v[1], 3))
    # 有用格子被判成什么
    uu = collections.Counter()
    for x in rows:
        if x['gold'] != 'assigned': continue
        tpx, rpx, cpx = index(D0[x['task']]); c = cpx.get((x['role'], x['tool']))
        uu[(c['duty'], c['told_not']) if c else 'missing'] += 1
    print('gold-useful cells by (duty, told_not):', dict(uu))
