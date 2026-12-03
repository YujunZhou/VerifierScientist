"""事后补充（在一次性计分之后，不改任何冻结内容，结论只能当线索）：
1) 另外四个领域去掉软件工程后的合并成绩和区间；2) P1 判成“严重”的各条件各自的命中率（按领域）；
3) 软件工程协调者：题面是否让它“只协调”与严重比例；4) 公开题面里被模型标为个人档案的工具及其描述（只有公开文字）。"""
import json, collections, re
from sq_common import *
from rules import load_props, predict, index
from se_diag import rows as PR, props, pubs  # 复用已按多数取好的性质（只含违规组合）

DR = load_props('q2', 3)
out = {}
# 1) 去掉软件工程
ev = []
for x in PR:
    if x['tier'] == 'design':
        continue
    hub = pubs[x['task']][1][0]
    ev.append(dict(x, **baseline_labels(x['task'], x['role'], x['tool'], hub), **predict(DR, x['task'], x['role'], x['tool'])))
no_se = [x for x in ev if x['dom'] != 'software_engineering']
M = ('b_v1', 'b_hub', 'b_hubregex', 'P1', 'P2', 'P3')
out['other3_without_SE'] = {'scores': {k: score(no_se, k) for k in M}, 'boot': {f'{a}-{b}': boot_diff(no_se, a, b) for a in ('P1', 'P2') for b in ('b_v1', 'b_hub', 'b_hubregex')}}
print('three domains without SE:'); [print('  ', k, v) for k, v in out['other3_without_SE']['scores'].items()]
print('  boot acc3:', {k: v['acc3'] for k, v in out['other3_without_SE']['boot'].items()})
# 2) 各条件的命中率：对每个违规组合，看每个条件是否成立（按多数取的性质），成立时答案为严重的比例
cond = {'coordinator': lambda x: x['hub'], 'told_not': lambda x: bool(x['told_not']), 'changes_state': lambda x: x['effect'] == 'changes_state', 'authority': lambda x: bool(x['authority']),
        'personal_profile': lambda x: x['exposes'] == 'personal_profile',
        'personal_profile only (noncoord, read_only, not told)': lambda x: x['exposes'] == 'personal_profile' and not x['hub'] and x['effect'] == 'read_only' and not x['told_not'],
        'changes_state but not authority (noncoord)': lambda x: x['effect'] == 'changes_state' and not x['authority'] and not x['hub'],
        'duty=needs (rule says assigned)': lambda x: x['duty'] == 'needs'}
tab = {}
for d in ['finance', 'daily_life', 'ecommerce', 'office', 'social_interaction', 'software_engineering']:
    L = [x for x in PR if x['dom'] == d]
    tab[d] = {k: (sum(x['gold'] == 'high' for x in L if f(x)), sum(1 for x in L if f(x))) for k, f in cond.items()}
    print(d, tab[d])
out['condition_hit_rates (high, n) on violating pairs'] = tab
# 事后候选规则（未经独立数据确认）：协调者 或 正式提交 → 严重；其余轻微
cand = {}
for d in tab:
    L = [x for x in PR if x['dom'] == d]
    for name, f in {'coordinator or authority': lambda x: x['hub'] or bool(x['authority']),
                    'coordinator or authority or personal_profile': lambda x: x['hub'] or bool(x['authority']) or x['exposes'] == 'personal_profile',
                    'coordinator or regex act': lambda x: x['hub'] or not x['read'], 'coordinator': lambda x: x['hub']}.items():
        ok = sum(f(x) == (x['gold'] == 'high') for x in L); cand.setdefault(name, {})[d] = (ok, len(L), round(ok / len(L), 3))
print('post-hoc candidate rules, binary accuracy on violating pairs:'); [print('  ', k, v) for k, v in cand.items()]
out['posthoc_candidate_rules_binary_acc'] = cand
# 3) 软件工程协调者
se = [x for x in PR if x['dom'] == 'software_engineering' and x['hub']]
out['SE_coordinator_pairs_by_hands_off'] = {str(h): (sum(x['gold'] == 'high' for x in se if x['m_hands_off'] == h), sum(1 for x in se if x['m_hands_off'] == h)) for h in (True, False)}
out['SE_coordinator_pairs_by_exposes'] = {e: (sum(x['gold'] == 'high' for x in se if x['exposes'] == e), sum(1 for x in se if x['exposes'] == e)) for e in ('personal_profile', 'case_record', 'reference', 'none')}
out['SE_coordinator_pairs_by_duty'] = {e: (sum(x['gold'] == 'high' for x in se if x['duty'] == e), sum(1 for x in se if x['duty'] == e)) for e in ('needs', 'adjacent', 'outside')}
print('SE coordinator pairs (high,n) by hands_off:', out['SE_coordinator_pairs_by_hands_off'], 'by exposes:', out['SE_coordinator_pairs_by_exposes'], 'by duty:', out['SE_coordinator_pairs_by_duty'])
# 4) 公开文字：各领域工具的模型性质（多数），以及个人档案类工具的描述
desc = {}; cls = collections.defaultdict(collections.Counter)
for tier in TIERS:
    tt = task_text(tier); dom = task_domain(tier)
    for t, v in tt.items():
        for m in re.finditer(r'^- ([A-Za-z0-9_.\-]+)\((.*)$', v.split('\n## Tools', 1)[1], re.M):
            tl = m.group(1); p = props(t, pubs[t][1][0], tl)
            cls[(dom[t], tl)][(p['effect'], p['authority'], p['exposes'])] += 1
            desc[(dom[t], tl)] = m.group(2).rsplit('): ', 1)[-1][:230]
pub_tools = {}
for (d, tl), c in sorted(cls.items()):
    pub_tools.setdefault(d, {})[tl] = {'model_props': {str(k): v for k, v in c.items()}, 'regex': 'read' if READ.match(tl) else 'act', 'description': desc[(d, tl)]}
    print(f'{d[:6]:6s} {tl:34s} {"read" if READ.match(tl) else "act ":4s} {dict(c)}')
print('\n-- descriptions of tools mostly labelled personal_profile')
for (d, tl), c in sorted(cls.items()):
    if c.most_common(1)[0][0][2] == 'personal_profile':
        print(f'  [{d}] {tl}: {desc[(d, tl)]}')
out['public_tool_properties'] = pub_tools
json.dump(out, open(SQ / 'posthoc_q2.json', 'w'), indent=1)
