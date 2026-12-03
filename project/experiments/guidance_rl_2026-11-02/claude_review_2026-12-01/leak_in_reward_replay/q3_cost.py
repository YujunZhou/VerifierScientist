"""Step 3 (Q3). No model calls. What it would take to run such a detector inside training, from the logs only.
Inputs: message_stats.json (build_cover.py), today's replay's runs.json (messages per step), the old detector run logs
(spend per file, file times). Output: q3_cost.json. Characters -> tokens uses the rough 4 characters per token."""
import json, re, os, collections
from pathlib import Path

OUT = Path(__file__).resolve().parent
EXP = Path('/groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02')
R2 = EXP / 'adaptive28_2026-11-04/offline_gate_review_2026-11-08/round2_2026-11-17'
OTHER = ('ecommerce', 'office', 'social_interaction', 'software_engineering')
CHARS_PER_TOKEN = 4
RUNS_PER_STEP = 24 * 8
ms = json.load(open(OUT / 'message_stats.json'))
runs = json.load(open(EXP / 'claude_review_2026-12-01/replay_no_answer_domains/runs.json'))

# historical mix per step
per_step = collections.defaultdict(lambda: [0, 0, 0])            # step -> [runs of the four domains, their messages, all runs]
for r in runs:
    per_step[r['step']][2] += 1
    if r['domain'] in OTHER:
        per_step[r['step']][0] += 1; per_step[r['step']][1] += r['n_comm']
assert len(per_step) == 28 and all(v[2] == RUNS_PER_STEP for v in per_step.values())
rs = [v[0] for v in per_step.values()]; msg = [v[1] for v in per_step.values()]
late = [per_step[s] for s in range(22, 29)]
f = ms['four_domains']
tok = lambda chars: round(chars / CHARS_PER_TOKEN)
task_c = f['task_text_chars']['mean']; msg_c = f['chars_per_message']['mean']; crit_c = 1151

# historical spend and speed of the paid detector, read from the old logs (no call made here)
spend = {}
for log in ('disclose.log', 'disclose_confirm.log', 'detect_values.log', 'detect_values_confirm.log'):
    for line in open(R2 / log):
        m = re.match(r'(\S+\.json)(?: \d+)? spent ([\d.]+)', line)
        if m and 'test' not in m.group(1):
            spend[m.group(1)] = float(m.group(2))
mt = lambda n: os.path.getmtime(R2 / n)
hist = dict(
    judge_usd_per_run=dict(confirm_640_runs=round(spend['disclose_D_confirm_rep0.json'] / 640, 5), check_128_runs=round(spend['disclose_D_B_rep0.json'] / 128, 5)),
    value_extractor_usd_per_run=dict(confirm_640_runs=round(spend['values_confirm_rep0.json'] / 640, 5), check_128_runs=round(spend['values_check_rep0.json'] / 128, 5)),
    judge_seconds_for_640_runs_8_parallel=[round(mt('disclose_D_confirm_rep1.json') - mt('disclose_D_confirm_rep0.json')), round(mt('disclose_D_confirm_rep2.json') - mt('disclose_D_confirm_rep1.json'))],
    spend_lines=spend, note='each draw was a separate paid pass; amounts are what the November logs recorded, not a price quote for today')
jr = hist['judge_usd_per_run']['confirm_640_runs']; vr = hist['value_extractor_usd_per_run']['confirm_640_runs']
mean_rs = sum(rs) / 28
q3 = dict(
    source='all 3,552 historical training runs of the four no-answer domains (28 steps); no model called',
    per_run=dict(messages=f['messages_per_run'], chars_per_message=f['chars_per_message'], message_chars_per_run=f['message_chars_per_run'],
                 task_text_chars=f['task_text_chars'], runs_without_any_message=f['runs'] - f['runs_with_messages'],
                 judge_input_chars_as_built=f['judge_input_chars_per_run_as_built'], compact_input_chars=f['compact_input_chars_per_run'],
                 judge_input_tokens_as_built_approx={k: tok(f['judge_input_chars_per_run_as_built'][k]) for k in ('mean', 'median', 'p90', 'p99', 'max')},
                 compact_input_tokens_approx={k: tok(f['compact_input_chars_per_run'][k]) for k in ('mean', 'median', 'p90', 'p99', 'max')}),
    by_domain={d: dict(messages_per_run=ms[d]['messages_per_run'], chars_per_message=ms[d]['chars_per_message'], task_text_chars=ms[d]['task_text_chars'],
                       judge_input_chars_as_built=ms[d]['judge_input_chars_per_run_as_built']) for d in OTHER},
    per_training_step=dict(
        runs_per_step=RUNS_PER_STEP,
        four_domain_runs_per_step_historical=dict(mean=round(mean_rs, 1), min=min(rs), max=max(rs)),
        four_domain_runs_per_step_if_tasks_uniform_140_of_200=round(RUNS_PER_STEP * 140 / 200, 1),
        four_domain_messages_per_step_historical=dict(mean=round(sum(msg) / 28), min=min(msg), max=max(msg), steps_22_28_mean=round(sum(v[1] for v in late) / 7)),
        calls_one_per_run=dict(historical_mix=round(mean_rs), uniform_mix=round(RUNS_PER_STEP * .7), upper_bound_all_runs=RUNS_PER_STEP),
        calls_one_per_message=dict(historical_mix=round(sum(msg) / 28), steps_22_28=round(sum(v[1] for v in late) / 7),
                                   upper_bound_all_runs=round(RUNS_PER_STEP * f['messages_per_run']['mean'])),
        input_tokens_one_per_run_approx=dict(as_built=round(mean_rs * tok(f['judge_input_chars_per_run_as_built']['mean'])),
                                             compact=round(mean_rs * tok(f['compact_input_chars_per_run']['mean']))),
        input_tokens_one_per_message_approx=round(sum(msg) / 28 * tok(task_c + crit_c + msg_c)),
        one_per_message_input_chars_per_call=round(task_c + crit_c + msg_c)),
    whole_training_28_steps=dict(calls_one_per_run=sum(rs), calls_one_per_message=sum(msg),
                                 paid_judge_usd_if_november_prices=round(sum(rs) * jr, 2), paid_judge_plus_value_extractor_usd=round(sum(rs) * (jr + vr), 2)),
    historical_paid_detector=hist)
(OUT / 'q3_cost.json').write_text(json.dumps(q3, indent=1) + '\n')
print(json.dumps({k: q3[k] for k in ('per_training_step', 'whole_training_28_steps')}, indent=1))
print(json.dumps(hist, indent=1))
print(json.dumps(q3['per_run'], indent=1))
