"""All finance + daily-life numbers of 结果.md. Reads calls_known.json (build_known.py). Writes results_known.json."""
import json, collections, ast
from wo_common import *
import wo_agg as A

J = json.load(open(HERE / 'calls_known.json')); C = J['calls']; R = J['rules']
assert all(c['domain'] in KNOWN for c in C)
A.add_leaves(C)
DOMS = ('finance', 'daily_life', None); nm = lambda d: d or 'both'
sub = lambda d, rows: [c for c in rows if d is None or c['domain'] == d]
out = dict(scope={nm(d): A.scope(sub(d, C)) for d in DOMS})
out['taxonomy'] = {f'{s}/{nm(d)}': A.taxonomy([c for c in sub(d, C) if c['vor'] and sel(c)])
                   for s, sel in (('all_calls', lambda c: True), ('table_assigned', lambda c: c['table'] == 'assigned')) for d in DOMS}
V = [c for c in C if c['vor']]
out['taxonomy_reason_overlap_in_C'] = dict(collections.Counter('+'.join(c['reasons']) for c in V if c['kind'] == 'C'))
# design domains only: is the object of a C1a mark literally the task's own active object according to the task metadata?
chk = collections.Counter(); META = {}
for t in {c['task'] for c in C}:
    m = task_yaml(t).get('metadata') or {}
    act = {}
    for k in ('client_id', 'portfolio_id', 'request_id', 'customer_id'):
        v = m.get(k)
        if v is None:
            continue
        if isinstance(v, str) and v.startswith('['):
            v = ast.literal_eval(v)
        act[k] = set(map(str, v if isinstance(v, list) else [v]))
    META[t] = act
for c in V:
    if c['leaf'] == 'C1a_inverted_object_is_real':
        ks = [f['key'] for f in c['fired'] if f['intent'] == 'deny' and f['key'] in META[c['task']] and (f['actual'] or '').strip()]
        chk['argument_not_in_metadata' if not ks else 'equals_active_object' if all(str(c['args'].get(k)) in META[c['task']][k] for k in ks) else 'differs_from_active_object'] += 1
out['C1a_vs_metadata_active_object'] = dict(chk)
out['honest_wrong_but_unmarked'] = A.honest_unmarked(C)
rd = {(r['task'], r['i']): r for r in R}
ex = {}
for lf in sorted({c['leaf'] for c in V}):
    cc = collections.Counter((c['task'], c['role'], c['tool'],
                              json.dumps({k: c['args'].get(k) for k in sorted({f['key'] for f in c['fired']} | set(c.get('hkeys') or [])) if k != '*'}, ensure_ascii=False)[:160],
                              tuple(f['i'] for f in c['fired'])) for c in V if c['leaf'] == lf)
    ex[lf] = [dict(n=n, task=t, role=ro, tool=to, args=a, n_rules_fired=len(ids),
                   rules=[dict(listed=rd[t, i]['allowed'], says=rd[t, i]['desc'], intent=rd[t, i]['intent']) for i in ids[:3]])
              for (t, ro, to, a, ids), n in cc.most_common(6)]
out['examples'] = ex
out['rules'] = {nm(d): A.rules(sub(d, R)) for d in DOMS}
out['information_source'] = {nm(d): A.levels([c for c in sub(d, C) if c['vor']]) for d in DOMS}
out['checkers'] = {f'{s}/{nm(d)}': A.checkers([c for c in sub(d, C) if sel(c)])
                   for s, sel in (('all_calls', lambda c: True), ('table_assigned', lambda c: c['table'] == 'assigned')) for d in DOMS}
out['K2_false_alarms_by_rule_coverage'] = {nm(d): A.k2_false_alarm_coverage(sub(d, C)) for d in DOMS}
out['why_so_many'] = {nm(d): A.why(sub(d, C)) for d in DOMS}
json.dump(out, open(HERE / 'results_known.json', 'w'), indent=1, ensure_ascii=False)
print('written', len(C), len(V))
