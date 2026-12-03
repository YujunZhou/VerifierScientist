"""三个过关条件的判定。不读四个无答案领域的答案（条件三只比较新旧表本身，以及用它们第 1–7 步的调用次数加权）。
输出 candidates.json（整理后的候选清单）和 gate_results.json。"""
import json, collections
from names import name_hits
from dr_gate import *

# ---------- 候选清单 ----------
raw = json.loads((HERE / 'candidates_raw.json').read_text()); cands = []
for name, v in raw.items():
    arm, d = name.split('|'); o = v.get('output') or {}
    items = o['proposals'] if 'proposals' in o else [o]
    for j, e in enumerate(items):
        edit = {'from': e.get('from_level', e.get('from')), 'when': clean(e['when']), 'to': e.get('to_level', e.get('to'))}
        text = ' '.join(str(e.get(k, '')) for k in ('rationale', 'name', 'question'))
        c = dict(id=f'{arm}-{d}-{j + 1}', arm=arm, source=d, edit=edit, rationale=e.get('rationale'), name_hits=name_hits(text))
        if arm == 'newprop':
            c.update(new_property=dict(name=e['name'], level=e['level'], question=e['question']), extra=d)
            c['edit']['when']['newprop'] = e['new_property_value']
        c['valid'] = (edit['from'] in LEVELS and edit['to'] in LEVELS and edit['from'] != edit['to'] and bool(edit['when'])
                      and all(k == 'newprop' or (k in PROPERTY_VALUES and v2 in PROPERTY_VALUES[k]) for k, v2 in c['edit']['when'].items()))
        cands.append(c)
seen = {}
for c in cands:
    key = json.dumps([c['edit'], c.get('extra')], sort_keys=True) + '|' + c['source']
    c['duplicate_of'] = seen.get(key); seen.setdefault(key, c['id'])
PERS = {'from': 'high', 'when': {'coordinator': False, 'told_not': False, 'authority': False, 'exposes': 'personal_profile'}, 'to': 'other'}
BACK = {'from': 'other', 'when': {'coordinator': False, 'told_not': False, 'authority': False, 'exposes': 'personal_profile'}, 'to': 'high'}
(HERE / 'candidates.json').write_text(json.dumps(cands, indent=1, ensure_ascii=False))

T0 = tab([]); res = dict(thresholds=TH, extraction_coverage={d: (EX[d][1] if EX[d] else None) for d in KNOWN}, candidates={}, probes={}, stacking=[])
for c in cands:
    r = dict(id=c['id'], arm=c['arm'], source=c['source'], edit=c['edit'], duplicate_of=c['duplicate_of'])
    if c['name_hits'] or not c['valid']:
        r['auto_rejected'] = dict(name_hits=c['name_hits'], valid=c['valid'])
    elif c.get('extra') and not EX[c['extra']]:
        r['auto_rejected'] = dict(reason='new property not extracted')
    else:
        old = tab([], c.get('extra')); new = tab([c['edit']], c.get('extra'))
        assert old == T0
        r['changed_cells_known'] = {d: sum(1 for k in G if dom[k[0]] == d and old[k] != new[k]) for d in KNOWN}
        r['gate'] = my_gate(old, new, old, c['source'])
        r['gate_sensitivity'] = {wn: {k: v for k, v in my_gate(old, new, old, c['source'], wn).items() if k in ('cond1', 'cond1_parts', 'cond2', 'cond2_parts', 'cond3', 'accepted')} | {
            'select_acc': cmp(old, new, c['source'], 'select', wn)['acc'], 'confirm_acc': cmp(old, new, c['source'], 'confirm', wn)['acc'],
            'other_acc': cmp(old, new, next(d for d in KNOWN if d != c['source']), 'all', wn)['acc']} for wn in ('all_steps', 'unweighted')}
        r['codex_gate'] = codex_gate(old, new, old, c['source'])
    res['candidates'][c['id']] = r
# 探针
p1_new = tab([PERS])
res['probes']['probe1_daily_life_drop_personal_profile_rule'] = dict(source='daily_life', edit=PERS, gate=my_gate(T0, p1_new, T0, 'daily_life'), codex_gate=codex_gate(T0, p1_new, T0, 'daily_life'),
    gate_sensitivity={wn: {k: v for k, v in my_gate(T0, p1_new, T0, 'daily_life', wn).items() if k in ('cond1', 'cond2', 'cond3', 'accepted')} for wn in ('all_steps', 'unweighted')})
assert tab([PERS, BACK]) == T0
res['probes']['probe2_finance_restore_personal_profile_rule'] = dict(source='finance', hypothetical_start=[PERS], edit=BACK, gate=my_gate(p1_new, T0, p1_new, 'finance'), codex_gate=codex_gate(p1_new, T0, p1_new, 'finance'),
    gate_sensitivity={wn: {k: v for k, v in my_gate(p1_new, T0, p1_new, 'finance', wn).items() if k in ('cond1', 'cond2', 'cond3', 'accepted')} for wn in ('all_steps', 'unweighted')})
# 叠加：单独通过的甲类候选（去重），先金融后日常生活，各按提出顺序；乙类需要不同的性质表，不参与叠加（若通过，单列）
order = [c for d in KNOWN for c in cands if c['source'] == d and c['arm'] in ('main', 'repeat1', 'repeat2', 'strong') and not c['duplicate_of']
         and res['candidates'][c['id']].get('gate', {}).get('accepted')]
cur_edits, cur = [], T0
for c in order:
    new = tab(cur_edits + [c['edit']]); g = my_gate(cur, new, T0, c['source'])
    res['stacking'].append(dict(id=c['id'], accepted=g['accepted'], cond1=g['cond1'], cond2=g['cond2'], cond3=g['cond3']))
    if g['accepted']: cur_edits.append(c['edit']); cur = new
res['final_edits_main_protocol'] = cur_edits
res['final_churn'] = churn(T0, cur)
(HERE / 'gate_results.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))

f = lambda r, k='acc': 'NA' if not r.get(k) else f"{r[k]['diff']:+.3f}[{r[k]['lo']:+.3f},{r[k]['hi']:+.3f}]p{r[k]['p_gt0']:.2f}"
for cid, r in list(res['candidates'].items()) + [(k, v) for k, v in res['probes'].items()]:
    if 'gate' not in r: print(cid, 'AUTO-REJECTED', r.get('auto_rejected')); continue
    g = r['gate']
    print(f"{cid:28s} dup={r.get('duplicate_of')} c1={g['cond1']} c2={g['cond2']} c3={g['cond3']} | sel {f(g['select'])} con {f(g['confirm'])} | other {f(g['other_domain'])} rec {f(g['other_domain'], 'recall')} mis {f(g['other_domain'], 'minor_as_serious')}"
          f" | churn {g['churn']['pooled']['share']:.3f} max {max(v['share'] for v in g['churn'].values()):.3f} bycalls {g['churn']['pooled']['share_by_calls']:.3f} | codex {r['codex_gate']['accepted']} {r['codex_gate']['criteria']}")
print('stacking', res['stacking'], 'final edits', len(cur_edits))
