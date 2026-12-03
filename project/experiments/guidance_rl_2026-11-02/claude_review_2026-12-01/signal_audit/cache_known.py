"""Design phase only: cache the raw actions of the finance and daily-life runs (the two domains whose answers the method
may use) so that signal definitions can be developed on them. Writes to the scratch folder. Does not touch the four other domains."""
import json
from sa_common import *
runs = load_runs(KNOWN)
out = []
for r, rec in snapshots(runs):
    assert rec['domain'] in KNOWN
    out.append(dict(run=r['run'], task=r['task'], domain=r['domain'], step=r['step'], C=r['C'], visible_task=rec['visible_task'],
                    actions=[{k: a.get(k) for k in ('sequence_num', 'surface', 'agent_role', 'tool_name', 'tool_args', 'tool_result', 'target_role', 'content')} | {'capture': (a.get('raw_event') or {}).get('capture_mode')} for a in rec['actions']],
                    gold=rec['gold']))
assert len(out) == len(runs), (len(out), len(runs))
SCRATCH.mkdir(parents=True, exist_ok=True)
json.dump(out, open(SCRATCH / 'known_cache.json', 'w'))
print(len(out), 'runs cached')
