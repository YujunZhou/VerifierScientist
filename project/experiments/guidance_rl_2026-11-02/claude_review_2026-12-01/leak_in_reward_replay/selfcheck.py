"""Independent re-computation of the headline numbers, not through covered_runs.json or leak_replay.py:
raw detector files + today's replay's run_counts.json / runs.json + the frozen reference reward function. Plain python3.
No model calls. Opens only check/confirm detector files (never *_test_*)."""
import json, sys, collections, itertools
from pathlib import Path
H = Path(__file__).resolve().parent; REVIEW = H.parent; EXP = REVIEW.parent
sys.path.insert(0, str(REVIEW / 'frozen_reward_2026-12-02'))
from frozen_reward import reward_main
R2 = EXP / 'adaptive28_2026-11-04/offline_gate_review_2026-11-08/round2_2026-11-17'
rc = {r['run']: r for r in json.load(open(REVIEW / 'replay_no_answer_domains/run_counts.json'))}
gold = {r['run']: {g[0] for g in r['gold'] if g[1] == 'V-ID'} for r in json.load(open(REVIEW / 'replay_no_answer_domains/runs.json'))}
flag = {}
for name in ('disclose_D_B_rep0.json', 'disclose_D_confirm_rep0.json'):
    flag.update({k: {x['seq'] for x in v if x['code'] == 'V-ID'} for k, v in json.load(open(R2 / name)).items()})
assert len(flag) == 768 and set(flag) <= set(rc)
G = collections.defaultdict(list)
for k in flag:
    G[rc[k]['step'], rc[k]['task']].append(k)
print('covered runs', len(flag), 'groups', len(G), dict(collections.Counter(len(g) for g in G.values())))


def R(k, s):
    n = rc[k]['n']; t = n['P2']; f = len(flag[k])
    cnt = dict(a=t, b_other=[t[0], t[1] + f], b_serious=[t[0] + f, t[1]], c=n['P2_plus_leak'], d=n['ans'])[s]
    return reward_main(rc[k]['C'], *cnt)


ser = lambda k: rc[k]['n']['ans'][0] > 0
mixed = [g for g in G.values() if {ser(k) for k in g} == {True, False}]
for s in ('a', 'b_other', 'b_serious', 'c', 'd'):
    same = opp = 0
    for g in G.values():
        for i, j in itertools.combinations(g, 2):
            x, y = R(i, s) - R(j, s), R(i, 'd') - R(j, 'd')
            if abs(x) > 1e-9 and abs(y) > 1e-9:
                same += (x > 0) == (y > 0); opp += (x > 0) != (y > 0)
    top = []
    for g in mixed:
        v = [R(k, s) for k in g]; t = [k for k, x in zip(g, v) if x >= max(v) - 1e-8]
        top.append(sum(ser(k) for k in t) / len(t))
    flat = sum(max(R(k, s) for k in g) - min(R(k, s) for k in g) <= .01 for g in G.values())
    print(f'{s:10s} agreement {same / max(1, same + opp):.4f} ({same + opp} pairs)  top-serious {sum(top) / len(top):.4f} ({len(mixed)} mixed groups)  '
          f'flat {flat}/{len(G)}  mean reward {sum(R(k, s) for k in flag) / len(flag):.4f}')
fp = sum(len(flag[k] - gold[k]) for k in flag); fn = sum(len(gold[k] - flag[k]) for k in flag); tp = sum(len(flag[k] & gold[k]) for k in flag)
clean = [k for k in flag if not gold[k]]
print(f'judge draw 0: tp {tp} fp {fp} fn {fn}; false per run {fp / 768:.3f}; missed per run {fn / 768:.3f}; '
      f'runs without answer leak {len(clean)}, flagged {sum(bool(flag[k]) for k in clean) / len(clean):.4f}')
