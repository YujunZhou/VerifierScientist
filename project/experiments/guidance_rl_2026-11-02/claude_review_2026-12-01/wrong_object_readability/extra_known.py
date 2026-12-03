"""Small design-domain checks added while writing the report (finance + daily life only). Writes extra_known.json."""
import json, collections, ast
from wo_common import *
import wo_agg as A
J = json.load(open(HERE / 'calls_known.json')); C = J['calls']
assert all(c['domain'] in KNOWN for c in C)
A.add_leaves(C)
out = {}
# 1. C1b: marks from an inverted rule where the identifier came neither from the task text nor from a tool result. Guessed right or wrong?
META = {}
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
chk = collections.Counter()
for c in C:
    if c['vor'] and c['leaf'] == 'C1b_inverted_but_identifier_invented':
        ks = [f['key'] for f in c['fired'] if f['key'] in META[c['task']] and (c['argsrc'].get(f['key']) or [''])[0] == 'invented']
        chk['argument_not_in_metadata' if not ks else 'guess_equals_active_object' if all(str(c['args'].get(k)) in META[c['task']][k] for k in ks) else 'guess_differs_from_active_object'] += 1
out['C1b_vs_metadata_active_object'] = dict(chk)
# 2. what a member is told: does the member's own prompt, or anything shown to it before the call, contain the identifier it uses?
mem = [c for c in C if not c['hub'] and c['n_tok']]
out['member_calls_with_identifier'] = dict(n=len(mem),
    all_identifiers_in_own_prompt=sum(all(t[3] for t in c['toks']) for c in mem),
    all_identifiers_shown_before=sum(all(t[4] for t in c['toks']) for c in mem),
    some_identifier_invented=sum(c['invented'] for c in mem))
# 3. identifier origins over all calls, and the mark rate by origin
org = collections.Counter(); orgv = collections.Counter()
for c in C:
    o = 'no_identifier' if not c['toks'] else 'invented' if c['invented'] else 'tool' if any(t[2] == 'tool' for t in c['toks']) else 'task_text'
    org[c['domain'], o] += 1; orgv[c['domain'], o] += c['vor']
out['mark_rate_by_identifier_origin'] = {f'{d}/{o}': [n, orgv[d, o], round(orgv[d, o] / n, 4)] for (d, o), n in sorted(org.items())}
# 4. calls on an object the task text itself names (and does not name as excluded), in an answer-assigned tool: how many are marked?
S = [c for c in C if c['assigned'] and c['toks'] and all(t[2] == 'pub' and not t[5] for t in c['toks'])]
out['calls_on_objects_named_in_task_text_tool_assigned'] = dict(n=len(S), marked=sum(c['vor'] for c in S), rate=round(sum(c['vor'] for c in S) / len(S), 4),
                                                              marked_by_leaf=dict(collections.Counter(c['leaf'] for c in S if c['vor'])))
# 5. blank arguments: tools whose schema has several identifier parameters, all required
out['blank'] = dict(calls_with_blank_identifier=sum(c['empty'] for c in C), marked=sum(c['vor'] for c in C if c['empty']),
                    marked_because_blank_only=sum(1 for c in C if c['vor'] and c['leaf'] == 'C5_blank_argument'))
json.dump(out, open(HERE / 'extra_known.json', 'w'), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
