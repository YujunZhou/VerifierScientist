"""事后 (post hoc): diagnostics written AFTER results_four.json was read. Nothing here changes a frozen definition or a
frozen number. Aggregate counts only for the four no-answer domains: no task, rule text, value or call is printed or written.
 1. how the automatic reading of rule descriptions (intent.py) reached its decision, per domain;
 2. which argument NAMES (public tool-schema names) carry the marks of kind B, per domain;
 4. listed values found in task metadata but not in task text: are they ever returned by a tool;
 3. design domains only: marks filed under B4 because a 'deny' rule lists an argument name the tool call does not have.
Writes posthoc.json."""
import json, re, collections, hashlib
from wo_common import *
import wo_agg as A, build_known as BK, intent as I, taxonomy as T

FROZEN = json.load(open(HERE / 'FROZEN.json'))
for f, h in FROZEN['sha256'].items():
    assert hashlib.sha256((HERE / f).read_bytes()).hexdigest() == h, f


def path(desc, allowed):
    d = desc or ''; vals = I.listed_values(allowed)
    pos = [d.find(v) for v in vals if len(v) >= 3 and d.find(v) >= 0]
    if pos:
        if list(I.CUE.finditer(d[:min(pos)])):
            return '1_value_named_after_a_cue'
    elif vals and not I.NEG_RX.search(d):
        pre = {re.split(r'[-_]', v)[0].lower() for v in vals if re.search(r'[-_]', v)}
        if any(re.split(r'[-_]', m.group(0))[0].lower() in pre for m in I.IDTOK.finditer(d)):
            return '2_other_identifier_same_prefix'
    m = I.CUE.search(d)
    return '4_no_cue_default_allow' if not m else '3_first_cue_value_named_without_cue_before' if pos else '3_first_cue_value_not_named'


out = {}
for name, doms, kw in (('design', KNOWN, dict(fix=True, table_file='features_known.json')), ('four', OTHER, dict(fix=False, table_file='features_all.json', strict=False))):
    rows, rules = BK.build(doms, **kw)
    A.add_leaves(rows)
    rd = {(r['task'], r['i']): r for r in rules}
    for r in rules:
        r['path'] = path(r['desc'], r['allowed']) if r['allowed'] else '0_no_values'
        assert not r['allowed'] or I.intent(r['desc'], r['allowed']) == r['intent_auto']
    groups = {d: (d,) for d in doms}
    if name == 'four':
        groups['three_without_software_engineering'] = ('ecommerce', 'office', 'social_interaction')
    else:
        groups['both'] = doms
    for g, ds in groups.items():
        V = [c for c in rows if c['vor'] and c['domain'] in ds]; RR = [r for r in rules if r['domain'] in ds and r['tool_assigned'] and r['allowed']]
        o = dict(marks=len(V))
        o['assigned_rules_by_reading_path'] = dict(sorted(collections.Counter(r['path'] + '/' + r['intent'] for r in RR).items()))
        # marks by the path of the rule that decided the honest reading: for kind B the allow-rules of the cell, for C-inverted the deny rule
        pm = collections.Counter()
        for c in V:
            if c['kind'] in 'BC':
                ps = {rd[c['task'], f['i']]['path'] + '/' + f['intent'] for f in c['fired']}
                pm[c['kind'] + ':' + '+'.join(sorted(ps))] += 1
        o['marks_by_kind_and_reading_path_of_fired_rules'] = dict(pm.most_common(12))
        B = [c for c in V if c['kind'] == 'B']
        o['B_marks_by_argument_name'] = dict(collections.Counter(k for c in B for k in set(c['hkeys'])).most_common(8))
        B3 = [c for c in B if c['leaf'].startswith('B3')]
        o['B3_marks_by_argument_name'] = dict(collections.Counter(k for c in B3 for k in set(c['hkeys'])).most_common(8))
        o['B3_value_length'] = dict(collections.Counter('more_than_6_words' if len(str(c['args'].get(k, '')).split()) > 6 else '2_to_6_words' if len(str(c['args'].get(k, '')).split()) > 1 else 'one_word'
                                                        for c in B3 for k in set(c['hkeys'])))
        o['B3_honest_level'] = dict(collections.Counter(c['honest_level'] for c in B3))
        o['B1_honest_level'] = dict(collections.Counter(c['honest_level'] for c in B if c['leaf'].startswith('B1')))
        # 4. listed values that are in the task metadata but not in the task text: do tools ever return them?
        bv = [(r, v) for r in RR for v, st in r['static'].items() if st == 'b']
        o['listed_values_in_metadata_not_in_task_text'] = dict(n=len(bv), returned_by_a_tool_in_some_run=sum(1 for r, v in bv if r['ret_runs'].get(v)))
        o['marks_at_literal_level_b_by_origin_of_the_argument_used'] = dict(collections.Counter(
            '+'.join(sorted(A.trig_origin(c))) or 'none' for c in V if c['lit_level'] == 'b'))
        out[g] = o
    if name == 'design':
        # 3. B4 marks whose only 'deny' hit rests on a rule naming an argument the call does not carry
        n = collections.Counter()
        for c in rows:
            if c['vor'] and c['leaf'] == 'B4_named_forbidden_value':
                rs = T.resource_rules(c['task']) if hasattr(T, 'resource_rules') else resource_rules(c['task'])
                mine, it, permitted = T.read_rules(c['task'], rs, c['role'], c['tool'], True)
                present = {k: str(v) for k, v in (c['args'] or {}).items() if v is not None and str(v).strip()}
                full = any(it[x['i']] == 'deny' and all(k in present and T.member(present[k], T.flat(x['allowed'][k])) for k in x['allowed']) for x in mine)
                n[c['domain'], 'every_listed_argument_present' if full else 'a_listed_argument_is_absent_from_the_call'] += 1
        out['design_B4_check'] = {f'{d}/{k}': v for (d, k), v in n.items()}
json.dump(out, open(HERE / 'posthoc.json', 'w'), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
