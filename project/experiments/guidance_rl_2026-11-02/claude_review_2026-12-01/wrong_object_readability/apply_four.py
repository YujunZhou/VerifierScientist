"""ONE application of the frozen definitions to the four no-answer domains. Aggregate numbers only: nothing per task,
per rule or per call is printed or written. Refuses to run if a frozen file changed or if results_four.json exists."""
import json, hashlib, sys, collections
from wo_common import *
import wo_agg as A
import build_known as BK

FROZEN = json.load(open(HERE / 'FROZEN.json'))
for f, h in FROZEN['sha256'].items():
    assert hashlib.sha256((HERE / f).read_bytes()).hexdigest() == h, f'{f} changed after freezing'
assert not (HERE / 'results_four.json').exists(), 'already applied once'
rows, rules = BK.build(OTHER, fix=False, table_file='features_all.json', strict=False)
assert all(c['domain'] in OTHER for c in rows)
A.add_leaves(rows)
GROUPS = {d: (d,) for d in OTHER}
GROUPS['three_without_software_engineering'] = ('ecommerce', 'office', 'social_interaction')
GROUPS['four'] = OTHER
out = dict(replay_disagreements=dict(BK.MISMATCH))
for g, ds in GROUPS.items():
    S = [c for c in rows if c['domain'] in ds]; V = [c for c in S if c['vor']]; T = [c for c in S if c['table'] == 'assigned']
    out[g] = dict(scope=A.scope(S), taxonomy_all_calls=A.taxonomy(V), taxonomy_table_assigned=A.taxonomy([c for c in V if c['table'] == 'assigned']),
                  information_source=A.levels(V), checkers_all_calls=A.checkers(S), checkers_table_assigned=A.checkers(T),
                  K2_false_alarms_by_rule_coverage=A.k2_false_alarm_coverage(S), why_so_many=A.why(S),
                  rules=A.rules([r for r in rules if r['domain'] in ds]), honest_wrong_but_unmarked=A.honest_unmarked(S))
json.dump(out, open(HERE / 'results_four.json', 'w'), indent=1, ensure_ascii=False)
print('written', len(rows), dict(BK.MISMATCH))
