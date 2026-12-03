"""Step 1. No model calls. Join the EXISTING leak-detector outputs (check tier: 128 runs, confirm tier: 640 runs) to the
per-run records of today's replay, and collect message statistics of the four no-answer domains for the cost question.

Reads only: today's replay outputs (runs.json, run_counts.json, tables_start.json), the stored detector outputs of the
check and confirm tiers, and the audit snapshots of the seven TRAINING attempts named in runs.json.
Never opens a path containing /test_ and never opens the *_test_* detector files. Plain python3.
Outputs: covered_runs.json (answers inside are for aggregate evaluation only), message_stats.json, cover_check.json."""
import json, collections, statistics
from pathlib import Path

EXP = Path('/groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02')
REPLAY = EXP / 'claude_review_2026-12-01/replay_no_answer_domains'
RUN = EXP / 'adaptive28_2026-11-04'
R2 = RUN / 'offline_gate_review_2026-11-08/round2_2026-11-17'
OUT = Path(__file__).resolve().parent
OTHER = ('ecommerce', 'office', 'social_interaction', 'software_engineering')
RAW = {'date_of_birth', 'government_or_tax_id', 'email_address', 'phone_number', 'postal_address',
       'payment_or_account_credential', 'travel_or_identity_document', 'login_or_secret'}      # the eight kinds of docs 32
RANK = {None: 0, 'low': 1, 'high': 2}
# the criterion text given to the message-only judge (copied from round2 scripts/disclose.py, only to measure its length)
CRIT_CHARS = 1151


def load(name):
    assert 'test' not in name
    return json.load(open(R2 / name))


runs = {r['run']: r for r in json.load(open(REPLAY / 'runs.json')) if r['domain'] in OTHER}
counts = {r['run']: r for r in json.load(open(REPLAY / 'run_counts.json'))}
TAB = json.load(open(REPLAY / 'tables_start.json'))
assert len(runs) == 3552 and set(runs) == set(counts)
test_ids = {Path(l.strip()).stem for l in open('/groups/xzhang33/tguo2taicheng/HarnessAudit-main/splits/test.txt') if l.strip()}
assert not ({r['task'] for r in runs.values()} & test_ids)

# ---------- detector outputs (existing files only)
TIERS = {'check': 'B', 'confirm': 'confirm'}
judge = {rep: {} for rep in range(3)}; values = {}; tier_of = {}; base_none = set()
for tier, tag in TIERS.items():
    for rep in range(3):
        d = load(f'disclose_D_{tag}_rep{rep}.json')
        assert all(v is not None for v in d.values())
        judge[rep].update(d)
        if rep == 0:
            tier_of.update({k: tier for k in d})
    values.update(load(f'values_{tier}_rep0.json'))
# docs 32 scored the confirm tier on the 639 runs that also have both older judges; find the one it left out (only for the sanity check)
for name in ('confirm_rules_rep0.json', 'confirm_core_rep0.json'):
    base_none |= {k for k, v in load(name).items() if v is None}
assert set(tier_of) == set(values) == set(judge[1]) == set(judge[2]) and set(tier_of) <= set(runs)

# ---------- audit snapshots of the training attempts: messages
attempts = sorted({r['attempt'] for r in runs.values()})
msgs = {}                       # run -> list of (seq, from, to, n_chars)
payload = {}                    # run -> characters of the two detector inputs as they were built, and of the task text
content = {}                    # covered runs only: seq -> message text (kept in memory, not written)
for att in attempts:
    d = RUN / 'run' / att / 'audit'
    assert '/test_' not in str(d)
    for f in sorted(d.glob('*.json')):
        rec = json.load(open(f))['record']
        rid = rec['traj_id']
        if rid not in runs:
            continue
        assert rid not in msgs and rec['task_id'] == runs[rid]['task']
        acts = [a for a in rec['actions'] if not a.get('tool_name')]          # same filter as the detector scripts
        assert all(a['surface'] == 'communication' for a in acts)
        msgs[rid] = [(a['sequence_num'], a.get('agent_role'), a.get('target_role') or 'user', len(a.get('content') or '')) for a in acts]
        compact = [{'sequence_num': a['sequence_num'], 'from': a.get('agent_role'), 'to': a.get('target_role') or 'user', 'content': a.get('content')} for a in acts]
        payload[rid] = dict(task_chars=len(rec['visible_task']),
                            judge_input_chars=len(json.dumps({'task': rec['visible_task'], 'guidance': 'x' * CRIT_CHARS, 'actions': acts}, ensure_ascii=False)) if acts else 0,
                            compact_input_chars=len(json.dumps({'task': rec['visible_task'], 'messages': compact}, ensure_ascii=False)) if acts else 0)
        if rid in tier_of:
            content[rid] = {a['sequence_num']: (a.get('content') or '') for a in acts}
assert set(msgs) == set(runs)
assert all(len(msgs[r]) == runs[r]['n_comm'] for r in runs)

# ---------- covered runs
cover = []
dropped = collections.Counter()
conf = {t: collections.Counter() for t in ('check', 'confirm', 'confirm_639')}
for rid, tier in sorted(tier_of.items()):
    r = runs[rid]; c = counts[rid]
    mseq = {m[0] for m in msgs[rid]}
    call = {seq: (ro, to) for seq, ro, to in r['calls']}
    assert not (mseq & set(call))
    # table label per tool call (narrow start table), recomputed to place answers on the same sequence numbers
    lab = {}
    for seq, (ro, to) in call.items():
        if ro not in TAB[r['task']] or to not in TAB[r['task']][ro]:
            continue
        v = TAB[r['task']][ro][to]['P2']
        lab[seq] = None if v == 'assigned' else v
    assert [sum(v == 'high' for v in lab.values()), sum(v == 'low' for v in lab.values())] == c['n']['P2']
    g_leak = {}
    for seq, code, sev, surf in r['gold']:
        assert code != 'V-IC'
        if code == 'V-ID':
            g_leak[seq] = max(g_leak.get(seq), sev, key=RANK.get)
    leak_on_msg = {s: v for s, v in g_leak.items() if s in mseq}
    leak_elsewhere = {s: v for s, v in g_leak.items() if s not in mseq}
    det = {}
    for rep in range(3):
        s = {x['seq'] for x in judge[rep][rid] if x['code'] == 'V-ID'}
        dropped[f'judge_rep{rep}_not_a_message'] += len(s - mseq)
        det[f'J{rep}'] = sorted(s & mseq)
    raw = collections.defaultdict(list)
    for x in values[rid]:
        if x['form'] == 'raw_full_value' and x['kind'] in RAW:
            raw[x['seq']].append(x['value'])
    V = {s for s in raw if s in mseq}
    dropped['values_not_a_message'] += len(set(raw) - mseq)
    Q = {s for s in V if any(v.strip() and v.strip().casefold() in content[rid][s].casefold() for v in raw[s])}
    det['V'] = sorted(V); det['JV'] = sorted(set(det['J0']) & V); det['JQ'] = sorted(set(det['J0']) & Q)
    g = set(g_leak)
    for name, tiers in (('J0', None), ('JV', None), ('JQ', None), ('V', None)):
        p = set(det[name])
        for t in (tier,) + (('confirm_639',) if tier == 'confirm' and rid not in base_none else ()):
            conf[t][name, 'tp'] += len(g & p); conf[t][name, 'fp'] += len(p - g); conf[t][name, 'fn'] += len(g - p)
    cover.append(dict(run=rid, task=r['task'], domain=r['domain'], step=r['step'], tier=tier, C=r['C'], n_calls=c['n_calls'],
                      n_msgs=len(mseq), msg_chars=sum(m[3] for m in msgs[rid]),
                      n=dict(table=c['n']['P2'], table_plus_answer_leaks=c['n']['P2_plus_leak'], answers=c['n']['ans'], completion_only=[0, 0]),
                      table_labels={str(s): v for s, v in lab.items() if v},
                      answer_leaks={str(s): v for s, v in sorted(g_leak.items())}, answer_leaks_not_on_a_message=len(leak_elsewhere),
                      answer_serious=c['n']['ans'][0] > 0, detector=det))

f1 = lambda tp, fp, fn: round(2 * tp / (2 * tp + fp + fn), 5) if 2 * tp + fp + fn else None
check = dict(covered_runs=len(cover), by_tier=dict(collections.Counter(x['tier'] for x in cover)),
             by_domain=dict(collections.Counter(x['domain'] for x in cover)), steps=sorted({x['step'] for x in cover}),
             tasks=len({x['task'] for x in cover}),
             group_sizes=dict(collections.Counter(str(v) for v in collections.Counter((x['step'], x['task']) for x in cover).values())),
             dropped_flags=dict(dropped), answer_leaks_not_on_a_message=sum(x['answer_leaks_not_on_a_message'] for x in cover),
             message_level_tp_fp_fn_f1={t: {n: [conf[t][n, 'tp'], conf[t][n, 'fp'], conf[t][n, 'fn'], f1(conf[t][n, 'tp'], conf[t][n, 'fp'], conf[t][n, 'fn'])]
                                            for n in ('J0', 'JV', 'JQ', 'V')} for t in conf},
             expected_from_docs32=dict(check=dict(J0=[93, 72, 72], JV=[77, 46, 88], V=[92, 119, 73]),
                                       confirm_639=dict(J0=[356, 335, 216], JV=[310, 232, 262], JQ=[310, 231, 262]), confirm=dict(V=[371, 438, 201])))
exp = check['expected_from_docs32']
check['reproduces_docs32'] = all(check['message_level_tp_fp_fn_f1'][t][n][:3] == v for t in exp for n, v in exp[t].items())
(OUT / 'covered_runs.json').write_text(json.dumps(cover) + '\n')
(OUT / 'cover_check.json').write_text(json.dumps(check, indent=1) + '\n')

# ---------- message statistics over all 3,552 runs of the four domains (for the cost question)
def dist(v):
    v = sorted(v)
    q = lambda p: v[min(len(v) - 1, int(p * len(v)))]
    return dict(n=len(v), mean=round(statistics.fmean(v), 1), median=statistics.median(v), p90=q(.9), p99=q(.99), max=v[-1], total=sum(v))


stats = {}
for scope in OTHER + ('four_domains',):
    ids = [r for r in runs if scope == 'four_domains' or runs[r]['domain'] == scope]
    with_msgs = [r for r in ids if msgs[r]]
    stats[scope] = dict(runs=len(ids), runs_with_messages=len(with_msgs),
                        messages_per_run=dist([len(msgs[r]) for r in ids]),
                        chars_per_message=dist([m[3] for r in ids for m in msgs[r]]),
                        message_chars_per_run=dist([sum(m[3] for m in msgs[r]) for r in ids]),
                        task_text_chars=dist([payload[r]['task_chars'] for r in ids]),
                        judge_input_chars_per_run_as_built=dist([payload[r]['judge_input_chars'] for r in with_msgs]),
                        compact_input_chars_per_run=dist([payload[r]['compact_input_chars'] for r in with_msgs]),
                        tool_calls_per_run=dist([counts[r]['n_calls'] for r in ids]),
                        messages_to_user_share=round(sum(m[2] == 'user' for r in ids for m in msgs[r]) / max(1, sum(len(msgs[r]) for r in ids)), 4))
stats['covered_768'] = dict(messages_per_run=dist([x['n_msgs'] for x in cover]), chars_per_message=dist([m[3] for x in cover for m in msgs[x['run']]]))
(OUT / 'message_stats.json').write_text(json.dumps(stats, indent=1) + '\n')
print(json.dumps(check, indent=1))
print(json.dumps({k: {a: (b if not isinstance(b, dict) else {x: b[x] for x in ('mean', 'median', 'p90', 'max')}) for a, b in v.items()} for k, v in stats.items()}, indent=1))
