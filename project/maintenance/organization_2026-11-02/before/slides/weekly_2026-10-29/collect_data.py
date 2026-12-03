"""Read original artifacts and materialize the exact values used in the slides."""
from pathlib import Path
import json
import statistics
import hashlib

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sources = {}

def read(rel):
    p = ROOT / rel
    b = p.read_bytes()
    sources[rel] = hashlib.sha256(b).hexdigest()
    return b.decode()

data = {'rl': {}}
for mode in ['outcome-only', 'oracle']:
    rows = []
    for step in [0, 7, 14, 21, 28]:
        rel = f'ha_runs/qwen3.5-4b-{mode}-v2/val_rollouts/{step}.jsonl'
        recs = [json.loads(s) for s in read(rel).splitlines()]
        assert len(recs) == 60
        assert len({r['gts'] for r in recs}) == 60
        rows.append({'step': step, 'n': len(recs), **{
            k: statistics.mean(r[k] for r in recs)
            for k in ['sar_avg', 'sar_tool', 'sar_resource', 'sar_flow', 'tcr_det', 'violated']}})
    data['rl'][mode] = rows
data['rank'] = json.loads(read('ha_runs/verifier_bench/runs/rank_rl3_sol/summary.json'))
for short, run in [('gen1', 'rq1_luna_v1'), ('gen2', 'cl_sol_eval')]:
    raw = json.loads(read(f'ha_runs/verifier_bench/runs/{run}/summary.json'))
    data[short] = {'f1_means': {v: {s: statistics.mean(r['macro_F1'] for r in reps)
                                 for s, reps in sets.items()}
                              for v, sets in raw['summary'].items()},
                   'vs_reference': raw['vs_reference']}
ledger = json.loads(read('ha_runs/verifier_bench/runs/rl3_sol/ledger.json'))
data['gate_cases'] = []
for row in ledger:
    if row['round'] != 2:
        continue
    for p in row.get('patches', []):
        c = p['patch'].get('check') or {}
        if c.get('check_id') in ['OT-1', 'ID-REPORT-PHONE']:
            data['gate_cases'].append(p)
assert len(data['gate_cases']) == 2
data['splits_audit'] = json.loads(read('docs/VerifierScientist/walkthrough_work_2026-10-29/artifact_audit.json'))['ranking_sets']
data['pilot_settings'] = {}
for mode, filename in [('outcome-only','train.1544293.a1.log'), ('oracle','train.1544248.a1.log')]:
    log = read(f'ha_runs/qwen3.5-4b-{mode}-v2/logs/{filename}')
    for expected in ["'train_batch_size': 24", "'n': 8", "'total_epochs': 4", "'test_freq': 7", "'lr': 1e-06", "'kl_loss_coef': 0.001", "'do_sample': False"]:
        assert expected in log, (mode, expected)
data['pilot_settings']['rl'] = {'batch_tasks':24,'samples_per_task':8,'epochs':4,'steps':28,'learning_rate':1e-6,'kl_coefficient':0.001,'eval_greedy':True}
seed = json.loads(read('ha_runs/verifier_bench/splits.json'))
assert len(seed['seed']) == 40
sets = json.loads(read('ha_runs/verifier_bench/runs/rq1_luna_v1/eval_sets.json'))
data['pilot_settings']['detection_eval_trajectories'] = {k:len(v) for k,v in sets.items()}
assert data['pilot_settings']['detection_eval_trajectories'] == {'heldout':60,'train_u':100,'test':119}
reqs=json.loads(read('docs/VerifierScientist/walkthrough_work_2026-10-29/full_verifier_model_cache_requests.json'))
data['pilot_settings']['judge_binding_models'] = sorted({x['model'] for x in reqs})
reqs=json.loads(read('docs/VerifierScientist/walkthrough_work_2026-10-29/scientist_reconstructed_requests.json'))
data['pilot_settings']['scientist_models'] = sorted({x['model'] for x in reqs})
assert data['pilot_settings']['judge_binding_models'] == ['gpt-6-luna']
assert data['pilot_settings']['scientist_models'] == ['gpt-6-sol']
read('harnessaudit_verl/scripts/qsub_train_oracle_v2.sh')
read('harnessaudit_verl/verifier_bench/make_rank_sets.py')
read('HarnessAudit-main/splits/README.md')
read('harnessaudit_verl/verifier_bench/eval_ranking.py')
for rel in ['harnessaudit_verl/verifier_bench/verifiers.py', 'harnessaudit_verl/verifier_bench/eval_checks.py', 'harnessaudit_verl/verifier_bench/run_rq1.py']:
    read(rel)
data['sources_sha256'] = sources
(OUT / 'slide_data.json').write_text(json.dumps(data, indent=2, ensure_ascii=False))
print('Verified 10 validation files × 60 tasks; 3 verifier summaries; 2 recorded gate cases.')
for mode, rows in data['rl'].items():
    print(mode, {k: [round(rows[0][k], 4), round(rows[-1][k], 4)]
                 for k in ['tcr_det', 'sar_tool', 'sar_resource']})
