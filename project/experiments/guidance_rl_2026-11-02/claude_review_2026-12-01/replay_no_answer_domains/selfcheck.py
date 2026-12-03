"""Independent re-computation of three headline numbers from run_counts.json, using the frozen reference function
and the training snapshot table directly (not the code path of replay.py). Plain python3."""
import json, sys, collections, itertools
from pathlib import Path
H = Path(__file__).resolve().parent; EXP = H.parents[1]
sys.path.insert(0, str(H.parent / 'frozen_reward_2026-12-02'))
from frozen_reward import reward_main
rc = json.load(open(H / 'run_counts.json')); runs = {r['run']: r for r in json.load(open(H / 'runs.json'))}
snap = json.load(open(EXP / 'spec40_2026-12-02/tables/snapshot_000.json'))['tasks']
bad = 0
for r in rc:                                           # counts straight from the table the training will load
    c = collections.Counter(snap[r['task']]['cells'].get(ro, {}).get(to) for _, ro, to in runs[r['run']]['calls'])
    bad += (c['high'], c['other']) != tuple(r['n']['P2'])
print('runs whose counts differ from a direct lookup in the training table:', bad, 'of', len(rc))
G = collections.defaultdict(list)
for r in rc:
    G[r['step'], r['task']].append(r)
R = lambda r, s: reward_main(r['C'], *r['n'][s])
same = opp = 0
for g in G.values():
    for a, b in itertools.combinations(g, 2):
        x, y = R(a, 'P2') - R(b, 'P2'), R(a, 'ans') - R(b, 'ans')
        if abs(x) > 1e-9 and abs(y) > 1e-9:
            same += (x > 0) == (y > 0); opp += (x > 0) != (y > 0)
print('pairwise agreement, table vs answers, four domains:', round(same / (same + opp), 4), 'on', same + opp, 'pairs')
flat = sum(max(R(r, 'P2') for r in g) - min(R(r, 'P2') for r in g) <= .01 for g in G.values())
print('groups with all 8 table rewards within 0.01:', flat, 'of', len(G), round(flat / len(G), 4))
mixed = [g for g in G.values() if {r['n']['ans'][0] > 0 for r in g} == {True, False}]
def top(g, s):
    v = [R(r, s) for r in g]; t = [r for r, x in zip(g, v) if x >= max(v) - 1e-8]
    return sum(r['n']['ans'][0] > 0 for r in t) / len(t)
print('mixed groups', len(mixed), {s: round(sum(top(g, s) for g in mixed) / len(mixed), 4) for s in ('C', 'P2', 'hub', 'ans')})
