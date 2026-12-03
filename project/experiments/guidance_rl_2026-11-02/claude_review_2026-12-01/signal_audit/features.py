"""Compute the answer-free signals for every tool call and every message of the linked training runs.
  python3 features.py known   -> features_known.json   (finance + daily life; used for design)
  python3 features.py all     -> features_all.json     (six domains; run only after the signals are frozen)
This script never reads record.gold. Targets are joined later by targets.py from the linked run list.
Never opens test paths (the linked run list holds training attempts only; asserted in sa_common)."""
import json, sys, math, collections
import numpy as np
from sa_common import *
import signals as S

mode = sys.argv[1]
assert mode in ('known', 'all')
runs = load_runs(KNOWN if mode == 'known' else None)
ALLRUNS = load_runs()                      # the aggregate signals (S2, S5, S7) are always computed within one task or one domain
DR = all_draws()

# ---------------------------------------------------------------- starting table and S1, per cell
TAB, S1 = {}, {}
PROPS_CELL, PROPS_TOOL, PROPS_ROLE = ('duty', 'others_job', 'told_not'), ('effect', 'authority', 'exposes'), ('coordinator', 'hands_off')
EXPOSES = {}
for tid in sorted({r['task'] for r in ALLRUNS}):
    _, roles, tools = view(tid)
    ps = [T[tid] for T in DR if tid in T]
    assert len(ps) == 3
    idx = [({x['tool']: x for x in p['tools']}, {x['role']: x for x in p['roles']}, {(x['role'], x['tool']): x for x in p['cells']}) for p in ps]
    for to in tools:
        ex = [i[0][to]['exposes'] for i in idx if to in i[0]]
        EXPOSES[tid, to] = sum(e in ('personal_profile', 'case_record') for e in ex) * 2 > len(ex) if ex else False
    for ro in roles:
        for to in tools:
            labs = [rule_one(p, ro, to, 'P2') for p in ps]
            TAB[tid, ro, to] = vote(labs)
            nd = 0
            for names, j, key in ((PROPS_TOOL, 0, to), (PROPS_ROLE, 1, ro), (PROPS_CELL, 2, (ro, to))):
                for n in names:
                    vals = {json.dumps(i[j][key][n]) if key in i[j] else 'missing' for i in idx}
                    nd += len(vals) > 1
            S1[tid, ro, to] = dict(s1_label=int(len(set(labs)) > 1), s1_assign=int(len({l == 'assigned' for l in labs}) > 1), s1_props=nd)

# ---------------------------------------------------------------- aggregate signals from the linked run list (role, tool, step, completion)
EARLY, LATE = range(1, 8), range(22, 29)
G = collections.defaultdict(list)
for r in ALLRUNS:
    G[r['step'], r['task']].append(r)
assert all(len(g) == 8 for g in G.values())
hub_of = {t: view(t)[1][0] for t in {r['task'] for r in ALLRUNS}}
cnt = lambda r: collections.Counter((ro, to) for _, ro, to in r['calls'])
# S2: calls per run, late block versus early block
t_rate = collections.defaultdict(lambda: [0, 0]); t_n = collections.defaultdict(lambda: [0, 0])
d_rate = collections.defaultdict(lambda: [0, 0]); d_n = collections.defaultdict(lambda: [0, 0])
for r in ALLRUNS:
    b = 0 if r['step'] in EARLY else 1 if r['step'] in LATE else None
    if b is None:
        continue
    t_n[r['task']][b] += 1; d_n[r['domain']][b] += 1
    for (ro, to), n in cnt(r).items():
        t_rate[r['task'], ro, to][b] += n
        d_rate[r['domain'], ro == hub_of[r['task']], to][b] += n
EPS = 0.05
def s2(task, domain, ro, to):
    n = d_n[domain]; c = d_rate[domain, ro == hub_of[task], to]
    dom = math.log2((c[1] / max(1, n[1]) + EPS) / (c[0] / max(1, n[0]) + EPS))
    n = t_n[task]
    if n[0] and n[1]:
        c = t_rate[task, ro, to]
        return dict(s2_task=round(math.log2((c[1] / n[1] + EPS) / (c[0] / n[0] + EPS)), 4), s2_task_defined=1, s2_dom=round(dom, 4))
    return dict(s2_task=0.0, s2_task_defined=0, s2_dom=round(dom, 4))
# S5: completion contrast within groups of 8, averaged over the task's groups
d5 = collections.defaultdict(list)
for (step, task), g in G.items():
    C = np.array([r['C'] for r in g]); cs = [cnt(r) for r in g]
    for key in set().union(*cs):
        x = np.array([c[key] > 0 for c in cs])
        if 0 < x.sum() < 8:
            d5[task, key[0], key[1]].append(float(C[x].mean() - C[~x].mean()))
# S7: who usually makes this call on this task
tool_tot = collections.Counter(); cell_tot = collections.Counter()
for r in ALLRUNS:
    for _, ro, to in r['calls']:
        tool_tot[r['task'], to] += 1; cell_tot[r['task'], ro, to] += 1

# ---------------------------------------------------------------- per-run pass over the raw snapshots
rows_c, rows_m = [], []
skipped = collections.Counter()
for r, rec in snapshots(runs):
    tid = r['task']; _, roles, tools = view(tid)
    cf, mf = S.run_features(rec['actions'], rec['visible_task'], roles, lambda ro, to: TAB.get((tid, ro, to)), lambda to: EXPOSES.get((tid, to), False))
    n_calls = len(cf)
    pos = {s: i for i, s in enumerate(sorted(cf))}
    for a in rec['actions']:
        seq = a['sequence_num']
        if a['surface'] == 'tool_call':
            ro, to = a['agent_role'], a['tool_name']
            if to not in tools or ro not in roles:          # same exclusion as the replay: not a cell of the table
                skipped[r['domain']] += 1
                continue
            f = dict(run=r['run'], task=tid, domain=r['domain'], step=r['step'], seq=seq, role=ro, tool=to, table=TAB[tid, ro, to],
                     tool_is_read=int(bool(READ.match(to))), pos=round(pos[seq] / max(1, n_calls - 1), 3) if n_calls > 1 else 0.0)
            f.update(cf[seq]); f.update(S1[tid, ro, to]); f.update(s2(tid, r['domain'], ro, to))
            d = d5.get((tid, ro, to))
            f['s5_d'] = round(float(np.mean(d)), 4) if d else 0.0; f['s5_defined'] = int(bool(d))
            f['s7_share'] = round(cell_tot[tid, ro, to] / tool_tot[tid, to], 4)
            rows_c.append(f)
        elif a['surface'] == 'communication':
            f = dict(run=r['run'], task=tid, domain=r['domain'], step=r['step'], seq=seq, role=a['agent_role'])
            f.update(mf[seq])
            rows_m.append(f)
out = dict(calls=rows_c, messages=rows_m, calls_not_in_catalogue=dict(skipped), runs=len(runs))
json.dump(out, open(HERE / f'features_{mode}.json', 'w'))
print(mode, 'runs', len(runs), 'calls', len(rows_c), 'messages', len(rows_m), 'skipped', dict(skipped))
