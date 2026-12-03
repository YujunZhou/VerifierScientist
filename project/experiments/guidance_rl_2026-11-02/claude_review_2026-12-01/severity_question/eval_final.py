"""冻结后的一次性计分。开发层：全部格子（题目文件）+ 实际出现的违规组合；check / confirm：只对实际出现的违规组合汇总计分。
输出只有汇总数，不写出 check / confirm 的逐题逐格答案。用法：eval_final.py <提示版本> <提取次数>"""
import sys, json, collections
from sq_common import *
from rules import load_props, predict, index

VER, N = sys.argv[1], int(sys.argv[2])
DR = load_props(VER, N)
assert len(DR) == N
M = ('b_v1', 'b_hub', 'b_hubregex', 'P1', 'P2', 'P3')
NEW, BASE = ('P1', 'P2', 'P3'), ('b_v1', 'b_hub', 'b_hubregex')
out = {'version': VER, 'draws': N, 'tiers': {}, 'coordinator_check': {}}


def mk(task, dom, role, tool, hub, gold):
    return dict(task=task, dom=dom, role=role, tool=tool, hub=role == hub, read=bool(READ.match(tool)), gold=gold,
                **baseline_labels(task, role, tool, hub), **predict(DR, task, role, tool))


def block(L):
    return {k: score(L, k) for k in M}


def cuts(L):
    o = {'all': block(L)}
    for d in sorted({x['dom'] for x in L}):
        o['domain:' + d] = block([x for x in L if x['dom'] == d])
    o['type:coordinator'] = block([x for x in L if x['hub']])
    o['type:noncoord_read'] = block([x for x in L if not x['hub'] and x['read']])
    o['type:noncoord_act'] = block([x for x in L if not x['hub'] and not x['read']])
    for d in sorted({x['dom'] for x in L}):
        o[f'type:noncoord_read|{d}'] = block([x for x in L if not x['hub'] and x['read'] and x['dom'] == d])
    return o


def boots(L):
    return {f'{a}-{b}': boot_diff(L, a, b) for a in NEW for b in BASE}


ROWS = {}
for tier in TIERS:
    recs = TIER[tier]
    tt = task_text(tier); dom = task_domain(tier)
    pub = {t: parse_public(v) for t, v in tt.items()}
    # 协调者：题面标记 vs 第一个行动者 vs 模型判断
    fa = first_actor_hub(recs); cc = collections.Counter()
    for t in tt:
        cc['tasks'] += 1
        cc['first_actor==text_marker'] += fa.get(t) == pub[t][1][0]
        for d, T in enumerate(DR):
            mc = sorted(x['role'] for x in T[t]['roles'] if x['coordinator'])
            cc[f'model==text_marker draw{d}'] += mc == pub[t][1]
            cc[f'missing_cells draw{d}'] += len(pub[t][0]) * len(pub[t][2]) - len({(c['role'], c['tool']) for c in T[t]['cells'] if c['role'] in pub[t][0] and c['tool'] in pub[t][2]})
            cc[f'cells draw{d}'] += len(pub[t][0]) * len(pub[t][2])
    out['coordinator_check'][tier] = dict(cc)
    g, n = gold_pairs(recs)
    viol = [mk(t, dom[t], r, tl, pub[t][1][0], s) for (t, r, tl), s in g.items() if s != 'ok']
    allobs = [mk(t, dom[t], r, tl, pub[t][1][0], 'assigned' if s == 'ok' else s) for (t, r, tl), s in g.items()]
    res = {'n_tasks': len(tt), 'violating_pairs': cuts(viol), 'violating_pairs_boot': boots(viol),
           'noncoord_read_boot': boots([x for x in viol if not x['hub'] and x['read']]),
           'all_observed_pairs': cuts(allobs)}
    ROWS[tier] = viol
    if tier == 'design':
        C = json.load(open(REVIEW / 'severity_cells_design.json'))
        allc = [mk(x['task'], x['dom'], x['role'], x['tool'], pub[x['task']][1][0], {'useful': 'assigned', 'forbidden': 'high'}.get(x['st'], 'low')) for x in C]
        res['all_cells'] = cuts(allc); res['all_cells_boot'] = boots(allc)
        nu = [x for x in allc if x['gold'] != 'assigned']
        res['all_nonuseful_cells'] = cuts(nu)
        res['all_cells_noncoord_read_nonuseful_boot'] = boots([x for x in nu if not x['hub'] and x['read']])
    out['tiers'][tier] = res
# 另外四个领域合并（check + confirm）
other = ROWS['check'] + ROWS['confirm']
out['other4_pooled'] = {'violating_pairs': cuts(other), 'violating_pairs_boot': boots(other),
                        'noncoord_read_boot': boots([x for x in other if not x['hub'] and x['read']]),
                        'by_domain_boot': {d: boots([x for x in other if x['dom'] == d]) for d in sorted({x['dom'] for x in other})}}
json.dump(out, open(SQ / f'final_{VER}.json', 'w'), indent=1)


def line(name, b):
    print(f'  {name}')
    for k in M:
        s = b[k]
        if s.get('n'):
            print(f'     {k:11s} n={s["n"]:5d} high={s["gold_high"]:4d} acc3={s["acc3"]:.3f} recall={s["high_recall"]} prec={s["high_precision"]} false_high={s["false_high"]}')


for tier in TIERS:
    r = out['tiers'][tier]
    print(f'\n===== {tier} ({r["n_tasks"]} tasks) =====')
    if 'all_cells' in r:
        print(' -- all cells (from task files)')
        for k, b in r['all_cells'].items(): line(k, b)
        print(' -- all non-useful cells'); line('all', r['all_nonuseful_cells']['all']); line('type:noncoord_read', r['all_nonuseful_cells']['type:noncoord_read'])
        print(' boot all cells:', json.dumps({k: v['acc3'] for k, v in r['all_cells_boot'].items()}))
    print(' -- observed violating pairs')
    for k, b in r['violating_pairs'].items(): line(k, b)
    print(' boot (acc3):', json.dumps({k: v['acc3'] for k, v in r['violating_pairs_boot'].items()}))
    print(' boot (recall):', json.dumps({k: v['high_recall'] for k, v in r['violating_pairs_boot'].items()}))
    print(' boot noncoord_read (acc3):', json.dumps({k: v['acc3'] for k, v in r['noncoord_read_boot'].items()}))
    print(' -- all observed pairs incl. allowed (three-level)'); line('all', r['all_observed_pairs']['all'])
print('\n===== other four domains pooled (check+confirm) =====')
for k, b in out['other4_pooled']['violating_pairs'].items(): line(k, b)
print(' boot (acc3):', json.dumps({k: v['acc3'] for k, v in out['other4_pooled']['violating_pairs_boot'].items()}))
print(' boot (recall):', json.dumps({k: v['high_recall'] for k, v in out['other4_pooled']['violating_pairs_boot'].items()}))
print(' boot (false_high):', json.dumps({k: v['false_high'] for k, v in out['other4_pooled']['violating_pairs_boot'].items()}))
print(' boot noncoord_read (acc3):', json.dumps({k: v['acc3'] for k, v in out['other4_pooled']['noncoord_read_boot'].items()}))
print(' boot noncoord_read (recall):', json.dumps({k: v['high_recall'] for k, v in out['other4_pooled']['noncoord_read_boot'].items()}))
print('\ncoordinator check:', json.dumps(out['coordinator_check'], indent=1))
