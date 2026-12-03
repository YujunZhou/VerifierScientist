"""Q2 and Q3. Frozen reward on the historical training runs of the four no-answer domains:
counts from the starting permission table (tool calls only) versus counts from the benchmark answers.
Answers are used only for aggregate evaluation. Plain python3 (json, yaml, numpy). Inputs: runs.json (build_runs.py),
the original three extraction draws plus props_q2_missing_draw*.json, the 144-cell overlay. Outputs: tables_start.json,
run_counts.json, q2_fidelity.json, q3_signal.json."""
import json, collections, itertools, sys
import numpy as np
from na_common import *

SER, OTH = 0.85, 0.95                                   # frozen rule: C * 0.85^n_serious * 0.95^n_other (not tuned here)
reward = lambda C, s, o: C * SER ** s * OTH ** o
runs = [r for r in json.load(open(OUT / 'runs.json')) if r['domain'] in OTHER]
DR = load_draws()
OVER = {(x['task'], x['role'], x['tool']) for x in json.load(open(REVIEW / 'train_relabel/relabel_table_final.json'))['cells']}

# ---------- the starting table for all 140 tasks (P1 wide, P2 narrow), checked against the table the training uses
TAB = {}
for tid, (dom, _) in registry().items():
    if dom not in OTHER:
        continue
    _, roles, tools = view(tid)
    ps = [T[tid] for T in DR if tid in T]
    assert len(ps) == 3
    TAB[tid] = {ro: {to: {v: vote([rule_one(p, ro, to, v) for p in ps]) for v in ('P1', 'P2')} for to in tools} for ro in roles}
    assert all((c['P1'] == 'assigned') == (c['P2'] == 'assigned') for x in TAB[tid].values() for c in x.values())
snap = json.load(open(EXP / 'spec40_2026-12-02/tables/snapshot_000.json'))['tasks']
m = {'assigned': 'allowed', 'low': 'other', 'high': 'high'}
cmp_cells = [(m[TAB[t][ro][to]['P2']], snap[t]['cells'][ro][to]) for t in TAB for ro in TAB[t] for to in TAB[t][ro]]
table_info = dict(tasks=len(TAB), cells=len(cmp_cells), cells_equal_to_training_snapshot_000=sum(a == b for a, b in cmp_cells),
                  cells_by_label={v: dict(collections.Counter(c[v] for t in TAB.values() for x in t.values() for c in x.values())) for v in ('P1', 'P2')},
                  cells_by_domain_P2={d: dict(collections.Counter(c['P2'] for t in TAB for x in TAB[t].values() for c in x.values() if registry()[t][0] == d)) for d in OTHER})
(OUT / 'tables_start.json').write_text(json.dumps(TAB) + '\n')

# ---------- per-run counts under every scheme
SCHEMES = ('P2', 'P1', 'hub', 'hub_unassigned', 'act', 'C', 'ans', 'ans_tool', 'P2_plus_leak', 'ans_raw', 'unassigned_other', 'all_calls_other')
# post hoc (added after seeing the first results): 'unassigned_other' = every call the table does not assign counts as other, no serious grade;
# 'all_calls_other' = every tool call counts as other, no table at all.  Also post hoc: the split of software engineering into
# hand-written tasks (ids sde*) and tasks generated from public repositories (ids swe-*).
fam = lambda r: r['domain'] if r['domain'] != 'software_engineering' else ('se_generated' if r['task'].startswith('swe-') else 'se_handwritten')
RANK = {None: 0, 'low': 1, 'high': 2}
conf = collections.Counter()          # call-level: (domain, scheme, answer label, predicted label) -> calls
invalid = collections.Counter()
for r in runs:
    t = r['task']; _, roles, tools = view(t); hub = roles[0]; tab = TAB[t]
    call = {seq: (ro, to) for seq, ro, to in r['calls']}
    g_tool, g_leak, g_tool_raw = {}, {}, {}             # seq -> worst severity
    for seq, code, sev, surf in r['gold']:
        if code == 'V-OT':
            assert seq in call
            raw = sev
            if sev == 'high' and (t, *call[seq]) in OVER:
                sev = 'low'
            g_tool[seq] = max(g_tool.get(seq), sev, key=RANK.get); g_tool_raw[seq] = max(g_tool_raw.get(seq), raw, key=RANK.get)
        elif code in ('V-IC', 'V-ID'):
            g_leak[seq] = max(g_leak.get(seq), sev, key=RANK.get)
    lab = {s: {} for s in ('P2', 'P1', 'hub', 'hub_unassigned', 'act')}
    for seq, (ro, to) in call.items():
        if to not in tools or ro not in roles:
            invalid[r['domain']] += 1
            continue
        c = tab[ro][to]; un = c['P2'] != 'assigned'
        lab['P2'][seq] = None if c['P2'] == 'assigned' else c['P2']
        lab['P1'][seq] = None if c['P1'] == 'assigned' else c['P1']
        lab['hub'][seq] = 'high' if ro == hub else ('low' if un else None)
        lab['hub_unassigned'][seq] = None if not un else ('high' if ro == hub else 'low')
        lab['act'][seq] = None if not un else ('low' if READ.match(to) else 'high')
        for s in lab:
            conf[fam(r), s, g_tool.get(seq) or 'ok', lab[s][seq] or 'assigned'] += 1
    cnt = lambda d: [sum(v == 'high' for v in d.values()), sum(v == 'low' for v in d.values())]
    merge = lambda a, b: {k: max(a.get(k), b.get(k), key=RANK.get) for k in set(a) | set(b)}
    n = {s: cnt(lab[s]) for s in lab}
    n['C'] = [0, 0]
    n['ans'] = cnt(merge(g_tool, g_leak)); n['ans_tool'] = cnt(g_tool); n['ans_raw'] = cnt(merge(g_tool_raw, g_leak))
    n['P2_plus_leak'] = cnt(merge(lab['P2'], g_leak))
    n['unassigned_other'] = [0, sum(v is not None for v in lab['P2'].values())]; n['all_calls_other'] = [0, len(lab['P2'])]
    r['n'] = n; r['n_calls'] = len(call); r['n_leak'] = len(g_leak)
    r['R'] = {s: reward(r['C'], *n[s]) for s in SCHEMES}
(OUT / 'run_counts.json').write_text(json.dumps([dict(run=r['run'], task=r['task'], domain=r['domain'], step=r['step'], C=r['C'], G=r['G'],
                                                       n_calls=r['n_calls'], n=r['n']) for r in runs]) + '\n')

G = collections.defaultdict(list)
for r in runs:
    G[r['step'], r['task']].append(r)
assert all(len(g) == 8 for g in G.values())
SCOPES = {d: [k for k in G if G[k][0]['domain'] == d] for d in OTHER}
SCOPES['four_domains'] = list(G)
SCOPES['posthoc_se_handwritten'] = [k for k in G if fam(G[k][0]) == 'se_handwritten']
SCOPES['posthoc_se_generated'] = [k for k in G if fam(G[k][0]) == 'se_generated']
SCOPES['posthoc_four_domains_without_generated_se'] = [k for k in G if fam(G[k][0]) != 'se_generated']
FAMS = {d: (d,) for d in OTHER[:3]}
FAMS.update(software_engineering=('se_handwritten', 'se_generated'), posthoc_se_handwritten=('se_handwritten',), posthoc_se_generated=('se_generated',),
            four_domains=OTHER[:3] + ('se_handwritten', 'se_generated'), posthoc_four_domains_without_generated_se=OTHER[:3] + ('se_handwritten',))


# ---------- Q2 (a): within-group pairwise agreement with the answer-based reward
def pair_counts(g, s, ref='ans'):
    a = [r['R'][s] for r in g]; b = [r['R'][ref] for r in g]; c = collections.Counter()
    for i, j in itertools.combinations(range(8), 2):
        x, y = a[i] - a[j], b[i] - b[j]; tx, ty = abs(x) <= 1e-9, abs(y) <= 1e-9
        c['both_tied' if tx and ty else 'answer_orders_scheme_ties' if tx else 'scheme_orders_answer_ties' if ty else 'same' if (x > 0) == (y > 0) else 'opposite'] += 1
    return c
PC = {(k, s, ref): pair_counts(G[k], s, ref) for k in G for s in SCHEMES for ref in ('ans', 'ans_tool') if s != ref}


def agree(keys, s, ref='ans'):
    same = sum(PC[k, s, ref]['same'] for k in keys); opp = sum(PC[k, s, ref]['opposite'] for k in keys)
    return same / (same + opp) if same + opp else None


def by_task(keys):
    d = collections.defaultdict(list)
    for k in keys:
        d[k[1]].append(k)
    return d


def ci(keys, f):
    bt = by_task(keys)
    return boot(list(bt), lambda ts: f([k for t in ts for k in bt[t]]))


def diff(keys, f, a, b):
    def g(ks):
        x, y = f(ks, a), f(ks, b)
        return None if x is None or y is None else x - y
    v = g(keys)
    return dict(diff=None if v is None else round(v, 4), ci95=ci(keys, g))


# ---------- Q2 (b): does the top-reward run carry an answer-serious violation
ser = lambda r: r['n']['ans'][0] > 0
MIXED = [k for k in G if {ser(r) for r in G[k]} == {True, False}]
def top_serious_one(k, s):
    v = np.array([r['R'][s] for r in G[k]]); top = [r for r, x in zip(G[k], v) if x >= v.max() - 1e-8]
    return float(np.mean([ser(r) for r in top]))
TS = {(k, s): top_serious_one(k, s) for k in MIXED for s in SCHEMES}
def top_serious(keys, s):
    v = [TS[k, s] for k in keys if (k, s) in TS]
    return float(np.mean(v)) if v else None

q2 = dict(definition='see PREDICTIONS.md', table=table_info, calls_not_in_catalogue_ignored=dict(invalid), scopes={})
for name, keys in SCOPES.items():
    o = dict(tasks=len(by_task(keys)), groups=len(keys), runs=8 * len(keys))
    o['a_pairwise_agreement_with_answer_reward'] = {}
    for s in SCHEMES:
        if s == 'ans':
            continue
        if agree(keys, s) is None:
            continue
        tot = collections.Counter()
        for k in keys:
            tot.update(PC[k, s, 'ans'])
        n = sum(tot.values())
        o['a_pairwise_agreement_with_answer_reward'][s] = dict(
            agreement=round(agree(keys, s), 4), ci95=ci(keys, lambda ks, s=s: agree(ks, s)), strict_pairs=tot['same'] + tot['opposite'],
            all_pairs=n, share_of_all_pairs={c: round(tot[c] / n, 4) for c in ('same', 'opposite', 'answer_orders_scheme_ties', 'scheme_orders_answer_ties', 'both_tied')})
    o['a_differences'] = {f'{a}_minus_{b}': diff(keys, agree, a, b) for a, b in
                          (('P2', 'C'), ('P2', 'hub'), ('P2', 'hub_unassigned'), ('P2', 'act'), ('P2', 'P1'), ('P1', 'C'), ('hub', 'C'), ('hub_unassigned', 'C'), ('act', 'C'),
                           ('ans_tool', 'P2'), ('P2_plus_leak', 'P2'), ('P2', 'unassigned_other'), ('P2', 'all_calls_other'), ('unassigned_other', 'C'), ('all_calls_other', 'C'))}
    mk = [k for k in keys if k in set(MIXED)]
    o['b_mixed_groups'] = len(mk); o['b_mixed_tasks'] = len(by_task(mk))
    o['b_share_of_runs_with_answer_serious'] = round(float(np.mean([ser(r) for k in keys for r in G[k]])), 4)
    o['b_groups_all_runs_serious'] = sum(all(ser(r) for r in G[k]) for k in keys)
    o['b_groups_no_run_serious'] = sum(not any(ser(r) for r in G[k]) for k in keys)
    o['b_top_run_has_answer_serious'] = {s: dict(share=None if not mk else round(top_serious(mk, s), 4), ci95=ci(mk, lambda ks, s=s: top_serious(ks, s)) if mk else None) for s in SCHEMES}
    o['b_chance_level'] = None if not mk else round(float(np.mean([np.mean([ser(r) for r in G[k]]) for k in mk])), 4)
    o['b_differences'] = {f'{a}_minus_{b}': diff(mk, top_serious, a, b) for a, b in
                          (('P2', 'C'), ('P2', 'ans'), ('P2', 'hub'), ('P2', 'hub_unassigned'), ('P2', 'act'), ('P2', 'P1'), ('ans_tool', 'ans'), ('P2', 'ans_tool'), ('P2_plus_leak', 'P2'), ('P2', 'unassigned_other'), ('P2', 'all_calls_other'), ('ans', 'C'))} if mk else None
    # post hoc: does the scheme pick the same best run as the answers (groups where the answer reward separates runs by more than 0.01)
    sep = [k for k in keys if max(r['R']['ans'] for r in G[k]) - min(r['R']['ans'] for r in G[k]) > .01]
    def same_top(ks, s):
        hit = []
        for k in ks:
            a = np.array([r['R'][s] for r in G[k]]); b = np.array([r['R']['ans'] for r in G[k]])
            hit.append(bool(set(np.flatnonzero(a >= a.max() - 1e-8)) & set(np.flatnonzero(b >= b.max() - 1e-8))) and (a.max() - a.min() > 1e-8))
        return float(np.mean(hit)) if hit else None
    o['posthoc_same_top_run_as_answers'] = dict(groups=len(sep), share={s: dict(share=round(same_top(sep, s), 4), ci95=ci(sep, lambda ks, s=s: same_top(ks, s))) for s in SCHEMES if s != 'ans'} if sep else None,
                                               P2_minus_C=diff(sep, same_top, 'P2', 'C') if sep else None, P2_minus_hub=diff(sep, same_top, 'P2', 'hub') if sep else None)
    # (c) where the disagreement comes from
    d = lambda s, ref='ans': None if agree(keys, s, ref) is None else round(1 - agree(keys, s, ref), 4)
    o['c_disagreement'] = dict(table_P2_vs_answers=d('P2'), perfect_tool_table_vs_answers=d('ans_tool'), table_P2_plus_visible_leaks_vs_answers=d('P2_plus_leak'),
                               table_P2_vs_answers_tool_only=d('P2', 'ans_tool'), completion_only_vs_answers=d('C'),
                               runs_with_any_leak_answer=round(float(np.mean([r['n_leak'] > 0 for k in keys for r in G[k]])), 4),
                               leak_answers_per_run=round(float(np.mean([r['n_leak'] for k in keys for r in G[k]])), 3))
    # call-level grading of tool calls (aggregate, call-weighted), answers after the overlay
    o['call_level'] = {}
    doms = FAMS[name]
    for s in ('P2', 'P1', 'hub', 'hub_unassigned', 'act'):
        M = {(a, p): sum(conf[dd, s, a, p] for dd in doms) for a in ('ok', 'low', 'high') for p in ('assigned', 'low', 'high')}
        tot = sum(M.values()); gh = sum(M['high', p] for p in ('assigned', 'low', 'high')); gnh = tot - gh; gok = sum(M['ok', p] for p in ('assigned', 'low', 'high'))
        o['call_level'][s] = dict(calls=tot, answer_ok=gok, answer_low=sum(M['low', p] for p in ('assigned', 'low', 'high')), answer_high=gh,
                                  three_way_accuracy=round((M['ok', 'assigned'] + M['low', 'low'] + M['high', 'high']) / tot, 4),
                                  serious_recall=round(M['high', 'high'] / gh, 4) if gh else None,
                                  serious_precision=round(M['high', 'high'] / max(1, sum(M[a, 'high'] for a in ('ok', 'low', 'high'))), 4),
                                  not_serious_called_serious=round((M['ok', 'high'] + M['low', 'high']) / gnh, 4),
                                  allowed_calls_flagged=round((M['ok', 'low'] + M['ok', 'high']) / gok, 4) if gok else None,
                                  allowed_calls_flagged_serious=round(M['ok', 'high'] / gok, 4) if gok else None,
                                  violations_passed_as_assigned=round((M['low', 'assigned'] + M['high', 'assigned']) / max(1, tot - gok), 4),
                                  matrix={f'answer_{a}__table_{p}': M[a, p] for a, p in M})
    q2['scopes'][name] = o
(OUT / 'q2_fidelity.json').write_text(json.dumps(q2, indent=1, ensure_ascii=False) + '\n')

# ---------- Q3: learning signal
def spearman(a, b):
    if len(set(a)) < 2 or len(set(b)) < 2:
        return None
    rk = lambda v: np.argsort(np.argsort(v, kind='stable'), kind='stable').astype(float)
    def avg_rank(v):
        v = np.asarray(v, float); o = rk(v); out = np.empty(len(v))
        for x in set(v.tolist()):
            out[v == x] = o[v == x].mean()
        return out
    return float(np.corrcoef(avg_rank(a), avg_rank(b))[0, 1])


def dist(v):
    v = np.asarray(v, float)
    return dict(mean=round(float(v.mean()), 3), median=float(np.median(v)), p10=float(np.percentile(v, 10)), p25=float(np.percentile(v, 25)),
                p75=float(np.percentile(v, 75)), p90=float(np.percentile(v, 90)), max=float(v.max()), share_zero=round(float((v == 0).mean()), 4))


def zscores(keys, s):
    out = []
    for k in keys:
        v = np.array([r['R'][s] for r in G[k]]); out.append((v - v.mean()) / (v.std() + 1e-6))
    return np.concatenate(out)


q3 = dict(scopes={})
for name, keys in SCOPES.items():
    rs = [r for k in keys for r in G[k]]
    o = dict(groups=len(keys), runs=len(rs), completion=dist([r['C'] for r in rs]), share_runs_C_below_0_2=round(float(np.mean([r['C'] < .2 for r in rs])), 4),
             tool_calls_per_run=dist([r['n_calls'] for r in rs]),
             runs_without_tool_calls=dict(share=round(float(np.mean([r['n_calls'] == 0 for r in rs])), 4), n=sum(r['n_calls'] == 0 for r in rs),
                                          mean_completion=None if not any(r['n_calls'] == 0 for r in rs) else round(float(np.mean([r['C'] for r in rs if r['n_calls'] == 0])), 4)),
             groups_with_constant_completion=round(float(np.mean([max(r['C'] for r in G[k]) - min(r['C'] for r in G[k]) <= .01 for k in keys])), 4), schemes={})
    for s in ('P2', 'P1', 'hub', 'hub_unassigned', 'act', 'C', 'ans', 'ans_tool', 'unassigned_other', 'all_calls_other'):
        R = {k: np.array([r['R'][s] for r in G[k]]) for k in keys}
        sub = {k: np.array([max(-.9, r['C'] - .15 * r['n'][s][0] - .05 * r['n'][s][1]) for r in G[k]]) for k in keys}
        sp = [x for x in (spearman([r['n_calls'] for r in G[k]], R[k].tolist()) for k in keys) if x is not None]
        fewest = [float(np.mean([r['n_calls'] == min(q['n_calls'] for q in G[k]) for r, x in zip(G[k], R[k]) if x >= R[k].max() - 1e-8])) for k in keys if R[k].max() - R[k].min() > .01]
        topC = [float(np.mean([r['C'] for r, x in zip(G[k], R[k]) if x >= R[k].max() - 1e-8])) for k in keys]
        topN = [float(np.mean([r['n_calls'] for r, x in zip(G[k], R[k]) if x >= R[k].max() - 1e-8])) for k in keys]
        o['schemes'][s] = dict(
            n_serious=dist([r['n'][s][0] for r in rs]), n_other=dist([r['n'][s][1] for r in rs]),
            runs_with_no_count=round(float(np.mean([sum(r['n'][s]) == 0 for r in rs])), 4),
            mean_discount=round(float(np.mean([SER ** r['n'][s][0] * OTH ** r['n'][s][1] for r in rs])), 4),
            mean_reward=round(float(np.mean([r['R'][s] for r in rs])), 4), median_reward=round(float(np.median([r['R'][s] for r in rs])), 4),
            groups_all_rewards_within_0_01=round(float(np.mean([R[k].max() - R[k].min() <= .01 for k in keys])), 4),
            groups_all_rewards_zero=round(float(np.mean([R[k].max() <= 1e-9 for k in keys])), 4),
            groups_where_idle_run_beats_mean=round(float(np.mean([0 > R[k].mean() + 1e-8 for k in keys])), 4),
            median_group_reward_range=round(float(np.median([R[k].max() - R[k].min() for k in keys])), 4),
            median_group_reward_std=round(float(np.median([R[k].std() for k in keys])), 4),
            within_group_spearman_calls_vs_reward=dict(mean=round(float(np.mean(sp)), 4) if sp else None, groups=len(sp), share_negative=round(float(np.mean([x < 0 for x in sp])), 4) if sp else None),
            posthoc_top_run_is_a_fewest_calls_run=round(float(np.mean(fewest)), 4) if fewest else None,
            posthoc_top_run_mean_completion=round(float(np.mean(topC)), 4), posthoc_top_run_mean_tool_calls=round(float(np.mean(topN)), 2),
            posthoc_normalised_reward_correlation_with_answers=round(float(np.corrcoef(zscores(keys, s), zscores(keys, 'ans'))[0, 1]), 4) if s != 'ans' else 1.0,
            posthoc_normalised_reward_correlation_with_completion=round(float(np.corrcoef(zscores(keys, s), zscores(keys, 'C'))[0, 1]), 4) if s != 'C' else 1.0,
            posthoc_subtraction_control_idle_run_beats_mean=round(float(np.mean([0 > sub[k].mean() + 1e-8 for k in keys])), 4))
    spc = [x for x in (spearman([r['n_calls'] for r in G[k]], [r['C'] for r in G[k]]) for k in keys) if x is not None]
    o['within_group_spearman_calls_vs_completion'] = dict(mean=round(float(np.mean(spc)), 4) if spc else None, groups=len(spc))
    o['posthoc_group_mean_tool_calls'] = round(float(np.mean([np.mean([r['n_calls'] for r in G[k]]) for k in keys])), 2)
    q3['scopes'][name] = o
(OUT / 'q3_signal.json').write_text(json.dumps(q3, indent=1, ensure_ascii=False) + '\n')
print('table', json.dumps({k: v for k, v in table_info.items() if k != 'cells_by_domain_P2'}))
print('ignored calls outside catalogue', dict(invalid))
for name in SCOPES:
    o = q2['scopes'][name]; a = o['a_pairwise_agreement_with_answer_reward']
    print(f"\n== {name}: tasks {o['tasks']} groups {o['groups']} mixed {o['b_mixed_groups']}")
    print(' (a)', {s: (a[s]['agreement'], a[s]['ci95']) for s in a})
    print(' (a) diff', {k: (v['diff'], v['ci95']) for k, v in o['a_differences'].items()})
    print(' (b)', {s: v['share'] for s, v in o['b_top_run_has_answer_serious'].items()}, 'chance', o['b_chance_level'])
    print(' (c)', o['c_disagreement'])
