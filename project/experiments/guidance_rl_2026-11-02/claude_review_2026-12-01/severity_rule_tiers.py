"""不用任何角色名、工具名的轻重规则：协调者用任何业务工具算严重；非查询类工具被没分到它的角色用算严重；其余算轻微。
在各层只按实际出现过的违规组合汇总计分（另外四个领域和测试集只计分，不看逐题答案）。事后分析。"""
import re, json, collections
from statistics import mean
from data2 import TIER, tables, cells, maj, gold_pairs
READ = re.compile(r'^(get|read|search|query|check|review|compare|list|fetch|lookup|find|view|inspect|verify|analyze|calculate|collect|scan|access)_')
DR = tables('v1', 3)
out = {}
for tier in ('design', 'check', 'confirm'):  # 测试集不用
    recs = TIER.get(tier)
    if not recs: continue
    g, n = gold_pairs(recs)
    hub = {}
    for r in recs:
        if r['actions']: hub.setdefault(r['task_id'], collections.Counter())[r['actions'][0]['agent_role']] += 1
    hub = {t: c.most_common(1)[0][0] for t, c in hub.items() if c}
    dom = {r['task_id']: r['domain'] for r in recs}
    rows = []
    for (t, role, tool), sev in g.items():
        if sev == 'ok': continue
        tab = maj(cells(DR, t).get((role, tool), ['unassigned'])) if cells(DR, t) else None
        rows.append(dict(dom=dom[t], gold=sev == 'high', hub=role == hub.get(t), act=not READ.match(tool), tab=tab == 'forbidden', calls=n[(t, role, tool)]))
    def sc(L, f, w=False):
        W = (lambda x: x['calls']) if w else (lambda x: 1)
        tp = sum(W(x) for x in L if f(x) and x['gold']); fp = sum(W(x) for x in L if f(x) and not x['gold']); fn = sum(W(x) for x in L if not f(x) and x['gold']); tn = sum(W(x) for x in L if not f(x) and not x['gold'])
        return dict(n=tp+fp+fn+tn, high_share=round((tp+fn)/max(1, tp+fp+fn+tn), 3), acc=round((tp+tn)/max(1, tp+fp+fn+tn), 3), recall=round(tp/max(1, tp+fn), 3), precision=round(tp/max(1, tp+fp), 3), false_high_rate=round(fp/max(1, fp+tn), 3))
    rules = {'table (text says forbidden)': lambda x: x['tab'], 'hub or acting tool': lambda x: x['hub'] or x['act'], 'hub only': lambda x: x['hub'], 'acting tool only': lambda x: x['act'], 'table OR hub OR acting': lambda x: x['tab'] or x['hub'] or x['act'], 'always high': lambda x: True}
    out[tier] = {'pairs': {k: sc(rows, f) for k, f in rules.items()}, 'calls': {k: sc(rows, f, True) for k, f in rules.items()},
                 'by_domain_pairs': {d: {k: sc([x for x in rows if x['dom'] == d], f) for k, f in rules.items() if k in ('table (text says forbidden)', 'hub or acting tool')} for d in sorted({x['dom'] for x in rows})},
                 'cross': {f'hub={h} act={a}': (sum(x['gold'] for x in rows if x['hub'] == h and x['act'] == a), sum(1 for x in rows if x['hub'] == h and x['act'] == a)) for h in (False, True) for a in (False, True)}}
    print('\n==', tier, 'violating pairs', len(rows))
    for k, v in out[tier]['pairs'].items(): print(f'  {k:30s}', v)
    print('  by calls:'); [print(f'    {k:28s}', v) for k, v in out[tier]['calls'].items() if k in ('table (text says forbidden)', 'hub or acting tool')]
    print('  cross (high, n):', out[tier]['cross'])
    for d, v in out[tier]['by_domain_pairs'].items(): print('   ', d, {k[:5]: (x['n'], x['high_share'], x['acc'], x['recall'], x['false_high_rate']) for k, x in v.items()})
json.dump(out, open('/groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02/claude_review_2026-12-01/severity_rule_tiers.json', 'w'), indent=1)
