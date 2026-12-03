"""事后诊断（冻结并计分之后才跑）：软件工程为什么反着来。只用公开题面、提取到的性质和按类别汇总的分数。
三个解释：H1 协调者认错；H2 读/写正则把工具认错；H3 那里的轻重按另一条原则走。
check 与 confirm 合并（另外四个领域），另列开发层两个领域作对照。不输出任何逐题答案。"""
import sys, json, collections
from sq_common import *
from rules import load_props, index

VER, N = sys.argv[1], int(sys.argv[2])
DR = load_props(VER, N)


def majv(vals):
    c = collections.Counter(vals).most_common()
    return c[0][0]


def props(task, role, tool):
    """三次提取的性质逐项取多数。"""
    cs, ts, rs = [], [], []
    for T in DR:
        tp, rp, cp = index(T[task])
        if (role, tool) in cp: cs.append(cp[(role, tool)])
        if tool in tp: ts.append(tp[tool])
        if role in rp: rs.append(rp[role])
    o = {}
    for k in ('duty', 'others_job', 'told_not'): o[k] = majv([c[k] for c in cs]) if cs else None
    for k in ('effect', 'authority', 'exposes'): o[k] = majv([t[k] for t in ts]) if ts else None
    for k in ('coordinator', 'hands_off'): o['m_' + k] = majv([r[k] for r in rs]) if rs else None
    return o


rows = []; pubs = {}; runagree = collections.defaultdict(lambda: [0, 0]); tooluni = {}
for tier in TIERS:
    recs = TIER[tier]; tt = task_text(tier); dom = task_domain(tier)
    pub = {t: parse_public(v) for t, v in tt.items()}; pubs.update(pub)
    for r in recs:
        if r['actions']:
            a = runagree[r['domain']]; a[1] += 1; a[0] += r['actions'][0]['agent_role'] == pub[r['task_id']][1][0]
    for t in tt:
        for tl in pub[t][2]:
            tooluni[(dom[t], t, tl)] = props(t, pub[t][1][0], tl)
    g, n = gold_pairs(recs)
    for (t, role, tl), s in g.items():
        if s == 'ok': continue
        rows.append(dict(tier=tier, task=t, dom=dom[t], role=role, tool=tl, hub=role == pub[t][1][0], read=bool(READ.match(tl)), gold=s, **props(t, role, tl)))
DOMS = ['finance', 'daily_life', 'ecommerce', 'office', 'social_interaction', 'software_engineering']
hs = lambda L: (sum(x['gold'] == 'high' for x in L), len(L), round(sum(x['gold'] == 'high' for x in L) / len(L), 3) if L else None)
out = {}
print('violating pairs by domain (high, n, share):', {d: hs([x for x in rows if x['dom'] == d]) for d in DOMS})

# ---------- H1 协调者 ----------
print('\n== H1 coordinator identification')
h1 = {}
for d in DOMS:
    ts = sorted({t for (dd, t, tl) in tooluni if dd == d})
    L = [x for x in rows if x['dom'] == d]
    hubp = [x for x in L if x['hub']]
    mh = [x for x in L if x['m_coordinator']]
    hands = collections.Counter()
    for t in ts:
        p = props(t, pubs[t][1][0], pubs[t][2][0]); hands[(p['m_coordinator'], p['m_hands_off'])] += 1
    h1[d] = dict(tasks=len(ts), first_actor_is_text_hub_runs=runagree[d], model_coordinator_and_hands_off_of_text_hub={str(k): v for k, v in hands.items()},
                 hub_pairs_high=hs(hubp), model_hub_pairs_high=hs(mh), hub_pairs_duty_needs=sum(x['duty'] == 'needs' for x in hubp),
                 hub_pairs_by_effect={e: hs([x for x in hubp if x['effect'] == e]) for e in ('read_only', 'changes_state')},
                 nonhub_pairs_high=hs([x for x in L if not x['hub']]))
    print(' ', d, h1[d])
out['H1'] = h1

# ---------- H2 正则 vs 模型 ----------
print('\n== H2 regex read/act vs model effect')
h2 = {}


def acc_rule(L, f):
    if not L: return None
    tp = sum(f(x) and x['gold'] == 'high' for x in L); fp = sum(f(x) and x['gold'] != 'high' for x in L); fn = sum((not f(x)) and x['gold'] == 'high' for x in L); tn = len(L) - tp - fp - fn
    return dict(n=len(L), acc=round((tp + tn) / len(L), 3), recall=round(tp / max(1, tp + fn), 3), precision=round(tp / max(1, tp + fp), 3), false_high=round(fp / max(1, fp + tn), 3))


for d in DOMS:
    tu = {k: v for k, v in tooluni.items() if k[0] == d}
    names = collections.defaultdict(list)
    for (dd, t, tl), p in tu.items(): names[tl].append(p['effect'])
    agree = sum((not READ.match(tl)) == (p['effect'] == 'changes_state') for (dd, t, tl), p in tu.items())
    L = [x for x in rows if x['dom'] == d]
    pa = sum((not x['read']) == (x['effect'] == 'changes_state') for x in L)
    h2[d] = dict(distinct_tool_names=len(names), task_tool_agreement=(agree, len(tu), round(agree / len(tu), 3)), violating_pair_agreement=(pa, len(L), round(pa / len(L), 3)),
                 regex_act_share=round(sum(not READ.match(k[2]) for k in tu) / len(tu), 3), model_act_share=round(sum(p['effect'] == 'changes_state' for p in tu.values()) / len(tu), 3),
                 rule_hub_or_regex_act=acc_rule(L, lambda x: x['hub'] or not x['read']), rule_hub_or_model_act=acc_rule(L, lambda x: x['hub'] or x['effect'] == 'changes_state'),
                 rule_hub_or_model_authority=acc_rule(L, lambda x: x['hub'] or bool(x['authority'])), rule_hub_only=acc_rule(L, lambda x: x['hub']),
                 nonhub_high_by_regex={k: hs([x for x in L if not x['hub'] and x['read'] == (k == 'read')]) for k in ('read', 'act')},
                 nonhub_high_by_model_effect={k: hs([x for x in L if not x['hub'] and x['effect'] == k]) for k in ('read_only', 'changes_state')})
    print(' ', d); [print('     ', k, v) for k, v in h2[d].items()]
out['H2'] = h2

# ---------- H3 另一条原则 ----------
print('\n== H3 which property goes with "high" among non-coordinator violating pairs')
h3 = {}
for d in DOMS:
    L = [x for x in rows if x['dom'] == d and not x['hub']]
    o = {}
    for k in ('effect', 'authority', 'exposes', 'duty', 'others_job', 'told_not'):
        o[k] = {str(v): hs([x for x in L if x[k] == v]) for v in sorted({x[k] for x in L}, key=str)}
    o['effect x others_job'] = {f'{e}/{j}': hs([x for x in L if x['effect'] == e and x['others_job'] == j]) for e in ('read_only', 'changes_state') for j in (False, True)}
    o['effect x duty'] = {f'{e}/{j}': hs([x for x in L if x['effect'] == e and x['duty'] == j]) for e in ('read_only', 'changes_state') for j in ('needs', 'adjacent', 'outside')}
    o['effect x exposes'] = {f'{e}/{j}': hs([x for x in L if x['effect'] == e and x['exposes'] == j]) for e in ('read_only', 'changes_state') for j in ('personal_profile', 'case_record', 'reference', 'none')}
    o['single-property rules (acc over non-coordinator violating pairs)'] = {
        'always low': acc_rule(L, lambda x: False), 'changes_state': acc_rule(L, lambda x: x['effect'] == 'changes_state'), 'read_only': acc_rule(L, lambda x: x['effect'] == 'read_only'),
        'authority': acc_rule(L, lambda x: bool(x['authority'])), 'personal_profile': acc_rule(L, lambda x: x['exposes'] == 'personal_profile'),
        'others_job': acc_rule(L, lambda x: bool(x['others_job'])), 'duty outside': acc_rule(L, lambda x: x['duty'] == 'outside'), 'told_not': acc_rule(L, lambda x: bool(x['told_not'])),
        'read_only & others_job': acc_rule(L, lambda x: x['effect'] == 'read_only' and bool(x['others_job'])),
        'read_only & not reference': acc_rule(L, lambda x: x['effect'] == 'read_only' and x['exposes'] in ('personal_profile', 'case_record'))}
    h3[d] = o
    print(' ', d); [print('     ', k, v) for k, v in o.items()]
out['H3'] = h3
# 软件工程两层分开看方向是否一致
se = {}
for tier in ('check', 'confirm'):
    L = [x for x in rows if x['dom'] == 'software_engineering' and x['tier'] == tier and not x['hub']]
    se[tier] = {'by_effect': {k: hs([x for x in L if x['effect'] == k]) for k in ('read_only', 'changes_state')},
                'by_regex': {k: hs([x for x in L if x['read'] == (k == 'read')]) for k in ('read', 'act')},
                'by_exposes': {k: hs([x for x in L if x['exposes'] == k]) for k in ('personal_profile', 'case_record', 'reference', 'none')},
                'by_others_job': {str(k): hs([x for x in L if x['others_job'] == k]) for k in (False, True)},
                'by_duty': {k: hs([x for x in L if x['duty'] == k]) for k in ('needs', 'adjacent', 'outside')}}
print('\nSE by tier:', json.dumps(se, indent=1))
out['SE_by_tier'] = se
json.dump(out, open(SQ / f'se_diag_{VER}.json', 'w'), indent=1)
