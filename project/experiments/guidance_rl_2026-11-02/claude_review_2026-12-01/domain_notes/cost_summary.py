"""Own spend from own call records (calls.jsonl), and unit costs. No answers. The shared ledger is read only for a cross-check."""
import json, collections, statistics, sys
from dn_common import *
import run_defs as RD
sys.path.insert(0, str(RUN / 'code_v4'))
from guidance_rl.core import digest
from guidance_rl.optimize import ALIGNED_JUDGE_PROMPT, AlignedVerdict
L = [json.loads(l) for l in open(CALLS)]
st = collections.defaultdict(lambda: [0, 0, 0.0])
for x in L:
    s = st[x['stage']]; s[0] += 1; s[1] += not x['cached']; s[2] += x['usd']
out = dict(own_total_usd=round(sum(x['usd'] for x in L), 4), by_stage={k: dict(requests=v[0], paid=v[1], usd=round(v[2], 4)) for k, v in sorted(st.items())},
           ledger_at_task_start=170.22865260000012, ledger_now=ledger())
out['ledger_moved_since_start'] = round(out['ledger_now'] - out['ledger_at_task_start'], 4)
# unit costs
notes = {Path(f).stem: json.load(open(f))['meta'] for f in glob.glob(str(DN / 'notes/*.json'))}
for c in ('N1', 'N2', 'N3'):
    v = [m['usd'] for n, m in notes.items() if m['condition'] == c and (m['domain'] in OTHER or c == 'N1')]
    if v:
        out[f'note_{c}_usd_each'] = dict(n=len(v), mean=round(statistics.mean(v), 4), min=round(min(v), 4), max=round(max(v), 4))
cl = client(); cost = lambda spec: json.load(open(cl.root / digest(spec)[:2] / (digest(spec) + '.json')))['usd_upper']
with_runs = {r['task'] for r in json.load(open(REPLAY / 'runs.json'))}
tasks = sorted(t for t, (d, _) in registry().items() if d in OTHER and t in with_runs)
n0 = [cost(cl.request_spec(RD.TOOL_PROMPT, public_text(t), RD.Props, model=MODEL_VERIFIER, salt=RD.tool_salt('N0', d))) for t in tasks for d in range(3)]
key2 = {x['key']: x for x in L}
def stage_cost(stage, tagfilter=lambda t: True):
    v = [x['usd'] for x in L if x['stage'] == stage and not x['cached'] and tagfilter(x['tag'])]
    return v
four = lambda tag: registry()[tag.split(':')[-1]][0] in OTHER
out['tools_usd_per_call'] = dict(N0=round(statistics.mean(n0), 5), N1=round(statistics.mean(stage_cost('tools:N1', four)), 5), N2=round(statistics.mean(stage_cost('tools:N2', four)), 5),
                                 calls_per_task=3)
sub = json.load(open(DN / 'out/leak_subset.json'))
ids = set(sub['runs']); R = [r for t in ('check', 'confirm') for r in public_runs(t) if r['traj_id'] in ids and any(not a.get('tool_name') for a in r['actions'])]
n0l = [cost(cl.request_spec(ALIGNED_JUDGE_PROMPT, RD.leak_user(r, RD.CRIT), AlignedVerdict, model=MODEL_VERIFIER, salt=RD.leak_salt('N0', 0))) for r in R]
sel = lambda tag: tag.split(':')[-1] in ids
per = {}
for stg in ('leaks:N1', 'leaks:N2', 'leaks:N3', 'leaks:N0fresh'):
    v = stage_cost(stg, sel)
    if v:
        per[stg] = round(sum(v) / len(R) / (2 if stg == 'leaks:N2' else 1), 5)     # N2 was run with both wordings on these runs
out['leaks_usd_per_run'] = dict(N0_first_attempt_2026_11_17=round(statistics.mean(n0l), 5), **per, runs=len(R))
(DN / 'out/cost_summary.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
