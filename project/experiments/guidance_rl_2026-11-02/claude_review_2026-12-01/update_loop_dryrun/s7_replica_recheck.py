"""事后追加二：复刻路日常生活方向第一条候选的干净复核——只用不在 Codex 提案份里的日常生活题。不读四个无答案领域的答案。"""
import json
from dr_gate import *
cands = {c['id']: c for c in json.loads((HERE / 'candidates.json').read_text())}
c = cands['replica-daily_life-1']; T0 = tab([]); new = tab([c['edit']])
cp = set(codex_split['propose']); out = dict(edit=c['edit'])
for wn in ('steps_1_7', 'all_steps', 'unweighted'):
    o = {}
    for name, ts in (('daily_life_not_in_codex_propose', [t for t in KNOWN_TASKS if dom[t] == 'daily_life' and t not in cp]),
                     ('of_which_my_select', [t for t in KNOWN_TASKS if dom[t] == 'daily_life' and t not in cp and S[t] == 'select']),
                     ('of_which_my_confirm', [t for t in KNOWN_TASKS if dom[t] == 'daily_life' and t not in cp and S[t] == 'confirm']),
                     ('of_which_my_propose', [t for t in KNOWN_TASKS if dom[t] == 'daily_life' and t not in cp and S[t] == 'propose']),
                     ('daily_life_in_codex_propose', [t for t in KNOWN_TASKS if dom[t] == 'daily_life' and t in cp]),
                     ('finance_all', [t for t in KNOWN_TASKS if dom[t] == 'finance'])):
        a = {t: v for t, v in cell_rows(ts, W[wn], G, T0).items() if v}; b = {t: v for t, v in cell_rows(ts, W[wn], G, new).items() if v}
        r = diff_boot(a, b) if a else {}
        o[name] = dict(tasks=len(a), tasks_changed=sum(1 for t in a if a[t] != b[t]), **{k: (None if v is None else {kk: round(vv, 4) for kk, vv in v.items()}) for k, v in r.items()})
    out[wn] = o
(HERE / 'replica_recheck.json').write_text(json.dumps(out, indent=1))
for wn in ('steps_1_7', 'all_steps', 'unweighted'):
    for k, v in out[wn].items(): print(wn, k, v['tasks'], v['tasks_changed'], v.get('acc'))
