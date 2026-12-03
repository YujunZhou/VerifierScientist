"""Fix the leak-detection subset of the four no-answer domains BEFORE any scoring. No answers are read.
From the 768 runs that have stored N0 detector outputs (check tier: 4 runs per task, confirm tier: 8 runs per task):
ecommerce, office, social_interaction: per task the 4 runs with the smallest sha256(run id) (all runs when a task has 4);
software_engineering: per task the 1 run with the smallest sha256(run id)."""
import json, collections
from dn_common import *

PER = {'ecommerce': 4, 'office': 4, 'social_interaction': 4, 'software_engineering': 1}
by = collections.defaultdict(list)
for tier in ('check', 'confirm'):
    for r in public_runs(tier):
        by[r['task_id']].append((r['traj_id'], r['domain'], tier, sum(not a.get('tool_name') for a in r['actions'])))
pick = []
for t in sorted(by):
    rows = sorted(by[t], key=lambda x: sha(x[0]))[:PER[by[t][0][1]]]
    pick += [dict(run=x[0], task=t, domain=x[1], tier=x[2], messages=x[3], half=half_of(t)) for x in rows]
out = dict(rule=__doc__, runs=[x['run'] for x in pick], detail=pick,
           by_domain=dict(collections.Counter(x['domain'] for x in pick)), tasks_by_domain={d: len({x['task'] for x in pick if x['domain'] == d}) for d in PER},
           runs_without_messages=sum(x['messages'] == 0 for x in pick), pool=sum(len(v) for v in by.values()))
(DN / 'out/leak_subset.json').write_text(json.dumps(out, indent=1) + '\n')
print({k: out[k] for k in ('by_domain', 'tasks_by_domain', 'runs_without_messages', 'pool')}, len(pick))
