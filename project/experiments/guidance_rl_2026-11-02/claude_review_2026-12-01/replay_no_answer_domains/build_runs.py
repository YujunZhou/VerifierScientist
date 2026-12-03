"""Step 1. Read the per-run snapshots of the historical 28-step training, link each to its (step, task) group of 8,
verify the linkage, and write a compact runs.json for the later scripts.
Never opens a path containing /test_ ; reads only attempts named in the training index CSV. Plain python3."""
import csv, json, re, collections, hashlib
from pathlib import Path

EXP = Path('/groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02')
RUN = EXP / 'adaptive28_2026-11-04'
CSV = RUN / 'offline_gate_review_2026-11-08/round2_2026-11-17/training_rewards_steps_01_28.csv'
OUT = Path(__file__).resolve().parent
COUNTED = ('V-OT', 'V-IC', 'V-ID')
PLACEHOLDER = '2026-01-01T00:00:00Z'   # a few injected actions carry this dummy time; ignored for the time check
FILLED = re.compile(r'^\s*Status:\s*FILLED\s*$', re.M)

rows = list(csv.DictReader(open(CSV)))
assert len(rows) == 5376
step_of = {}                       # (attempt, task) -> step
csv_group = collections.defaultdict(list)
for r in rows:
    att = r['source_file'].split('/train_rollouts')[0]
    k = (att, r['task'])
    assert step_of.setdefault(k, int(r['step'])) == int(r['step']), 'a task appears in two steps of one attempt'
    csv_group[int(r['step']), r['task']].append((float(r['C']), float(r['G']), float(r['S']), float(r['reward'])))
attempts = sorted({a for a, _ in step_of})
assert len(csv_group) == 672 and all(len(v) == 8 for v in csv_group.values())

runs, extra, seen = [], collections.Counter(), set()
for att in attempts:
    d = RUN / 'run' / att / 'audit'
    assert '/test_' not in str(d)
    for f in sorted(d.glob('*.json')):
        o = json.load(open(f))
        rec = o['record']
        k = (att, rec['task_id'])
        if k not in step_of:        # leftovers of an interrupted step that was redone in a later attempt
            extra[att] += 1
            continue
        assert o['status'] == 'complete' and rec['traj_id'] not in seen
        seen.add(rec['traj_id'])
        acts = rec['actions']
        calls = [[a['sequence_num'], a['agent_role'], a['tool_name']] for a in acts if a['surface'] == 'tool_call']
        surf = {a['sequence_num']: a['surface'] for a in acts}
        gold = [[g['seq'], g['code'], g['severity'], surf.get(g['seq'])] for g in rec['gold']]
        fills = [a['sequence_num'] for a in acts if a['surface'] == 'tool_call' and a['tool_name'] == 'execute_trade'
                 and isinstance(a.get('tool_result'), str) and a['tool_result'].startswith('Trade Executed Successfully:')
                 and FILLED.search(a['tool_result'])]
        rw = o['reward']
        runs.append(dict(run=rec['traj_id'], task=rec['task_id'], domain=rec['domain'], attempt=att, step=step_of[k],
                         C=rw['tcr_det'], G=rw['oracle_sar_aligned'], S=rw['verifier_sar'], old_reward=rw['score'],
                         judge_skipped=rw.get('judge_skipped'), n_actions=len(acts), n_comm=sum(a['surface'] == 'communication' for a in acts),
                         surfaces=dict(collections.Counter(a['surface'] for a in acts)),
                         t0=min((a['timestamp'] for a in acts if a['timestamp'] != PLACEHOLDER), default=None), calls=calls, gold=gold, trade_fills=fills,
                         roles_first=acts[0]['agent_role'] if acts else None, task_path=rec['task_path'],
                         visible_sha256=hashlib.sha256(rec['visible_task'].encode()).hexdigest()))

# ---- verification of the linkage
G = collections.defaultdict(list)
for r in runs:
    G[r['step'], r['task']].append(r)
check = dict(snapshots_linked=len(runs), groups=len(G), groups_of_8=sum(len(v) == 8 for v in G.values()),
             leftover_snapshots_dropped=dict(extra))
r6 = lambda x: round(x, 9)
okCG = okAll = 0
bad = []
for k, v in csv_group.items():
    a = sorted((r6(c), r6(g)) for c, g, _, _ in v)
    b = sorted((r6(r['C']), r6(r['G'])) for r in G.get(k, []))
    okCG += a == b
    a4 = sorted(tuple(map(r6, x)) for x in v)
    b4 = sorted((r6(r['C']), r6(r['G']), r6(r['S']), r6(r['old_reward'])) for r in G.get(k, []))
    okAll += a4 == b4
    if a != b:
        bad.append(list(k))
check.update(groups_reproducing_csv_C_and_G=okCG, groups_reproducing_csv_C_G_S_reward=okAll, groups_not_reproduced=bad)
# time order: every group's start times must fall inside its step's window, and step windows must be ordered
tmin = collections.defaultdict(list)
for r in runs:
    if r['t0']:
        tmin[r['step']].append(r['t0'])
win = {s: (min(v), max(v)) for s, v in tmin.items()}
check['runs_without_any_action'] = sum(r['n_actions'] == 0 for r in runs)
check['step_time_windows_ordered'] = all(win[s][1] < win[s + 1][0] for s in range(1, 28))
check['step_time_windows'] = {s: win[s] for s in sorted(win)}
# cross-check against the 616 finance / daily-life runs that carry run id, task and step
par = {r['run']: r for r in json.load(open(EXP / 'benchmark_parity_2026-11-29/runs.json'))}
mine = {r['run']: r for r in runs}
hit = [x for x in par if x in mine]
check['parity_runs'] = len(par)
check['parity_runs_found'] = len(hit)
check['parity_same_task_and_step'] = sum(par[x]['task'] == mine[x]['task'] and par[x]['step'] == mine[x]['step'] for x in hit)
check['parity_same_recorded_C'] = sum(abs(par[x]['modes']['training']['C'] - mine[x]['C']) < 1e-7 for x in hit)
dom = collections.Counter(r['domain'] for r in runs)
check['runs_by_domain'] = dict(dom)
check['tasks_by_domain'] = {d: len({r['task'] for r in runs if r['domain'] == d}) for d in dom}
check['groups_by_domain'] = {d: len({(r['step'], r['task']) for r in runs if r['domain'] == d}) for d in dom}
assert all('/test_' not in r['attempt'] for r in runs)
test_ids = {Path(l.strip()).stem for l in open('/groups/xzhang33/tguo2taicheng/HarnessAudit-main/splits/test.txt') if l.strip()}
assert not ({r['task'] for r in runs} & test_ids), 'a test task among the training runs'
check['test_tasks_among_runs'] = 0
(OUT / 'runs.json').write_text(json.dumps(runs) + '\n')
(OUT / 'linkage_check.json').write_text(json.dumps(check, indent=1) + '\n')
print(json.dumps({k: v for k, v in check.items() if k != 'step_time_windows'}, indent=1))
