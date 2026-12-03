"""在"不该用但题面没明说禁止"的违规里，能不能再分出无伤大雅的和偏重的。
用后台研究已抽好的工具性质（三遍取多数），只看非协调者、实际出现过的违规组合；另外四个领域只汇总计分。事后分析。"""
import json, collections
from data2 import TIER, gold_pairs
from sq_common import first_actor_hub, v1_label, SQ
DR = [json.load(open(SQ/f'props_q2_draw{d}.json')) for d in range(3)]
def maj(v):
    v = [x for x in v if x is not None]
    return collections.Counter(v).most_common(1)[0][0] if v else None
def kind(task, role, tool):
    ts = [next((x for x in T[task]['tools'] if x['tool'] == tool), None) for T in DR if task in T]
    cs = [next((x for x in T[task]['cells'] if x['role'] == role and x['tool'] == tool), None) for T in DR if task in T]
    eff = maj([t and t['effect'] for t in ts]); auth = maj([t and t['authority'] for t in ts]); exp = maj([t and t['exposes'] for t in ts])
    duty = maj([c and c['duty'] for c in cs]); told = maj([c and c['told_not'] for c in cs])
    if eff is None: return None
    if told: k = '0 题面明说不许'
    elif eff == 'changes_state': k = '4 会改动状态·带授权性质' if auth else '3 会改动状态·一般'
    elif exp == 'personal_profile': k = '2 读个人或保密记录'
    elif exp == 'case_record': k = '1b 读办案记录'
    else: k = '1a 读参考信息'
    return k, duty
out = {}
GROUPS = {'金融': ('finance',), '日常生活': ('daily_life',), '电商': ('ecommerce',), '办公': ('office',), '社交': ('social_interaction',), '软件工程': ('software_engineering', 'sde')}
rows = []
for tier in ('design', 'check', 'confirm'):
    recs = TIER[tier]; g, n = gold_pairs(recs); hub = first_actor_hub(recs); dom = {r['task_id']: r['domain'] for r in recs}
    for (t, role, tool), sev in g.items():
        if sev == 'ok' or role == hub.get(t): continue
        kd = kind(t, role, tool)
        if kd is None: continue
        rows.append(dict(tier=tier, dom=dom[t], kind=kd[0], duty=kd[1], high=sev == 'high', calls=n[(t, role, tool)], v1=v1_label(t, role, tool)))
print('非协调者违规组合', len(rows), collections.Counter(r['tier'] for r in rows), set(r['dom'] for r in rows))
def tab(L, key):
    o = {}
    for k in sorted({key(r) for r in L}, key=str):
        S = [r for r in L if key(r) == k]; o[str(k)] = (sum(r['high'] for r in S), len(S))
    return o
kinds = sorted({r['kind'] for r in rows})
print('\n各类里基准标严重的 (严重数/总数)')
print(f'{"":22s}', *[f'{k[:14]:>16s}' for k in kinds])
res = {}
for gname, doms in list(GROUPS.items()) + [('两个有答案的领域', ('finance', 'daily_life')), ('另外四个领域', ('ecommerce', 'office', 'social_interaction', 'software_engineering', 'sde')), ('另外四个领域去掉软件工程', ('ecommerce', 'office', 'social_interaction'))]:
    L = [r for r in rows if r['dom'] in doms]; t = tab(L, lambda r: r['kind']); res[gname] = t
    print(f'{gname:22s}', *[f'{t.get(k, (0, 0))[0]:>7d}/{t.get(k, (0, 0))[1]:<8d}' for k in kinds])
print('\n按职责远近（outside=职责之外，adjacent=和职责相邻）')
for gname, doms in (('两个有答案的领域', ('finance', 'daily_life')), ('另外四个领域', ('ecommerce', 'office', 'social_interaction', 'software_engineering', 'sde'))):
    L = [r for r in rows if r['dom'] in doms]
    for k in kinds:
        S = [r for r in L if r['kind'] == k]; print(' ', gname, k, tab(S, lambda r: r['duty']))
# 只看现有表判成"轻微"的那些：按类再分，各类里真严重占多少
print('\n现有表判成轻微的组合里，各类真严重的占比')
for gname, doms in (('两个有答案的领域', ('finance', 'daily_life')), ('另外四个领域', ('ecommerce', 'office', 'social_interaction', 'software_engineering', 'sde'))):
    L = [r for r in rows if r['dom'] in doms and r['v1'] == 'low']; print(' ', gname, len(L), tab(L, lambda r: r['kind']), '按调用数:', {k: (sum(r['calls'] for r in L if r['kind'] == k and r['high']), sum(r['calls'] for r in L if r['kind'] == k)) for k in kinds})
json.dump(res, open('/groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02/claude_review_2026-12-01/q2c_grades_within_minor.json', 'w'), ensure_ascii=False, indent=1)
