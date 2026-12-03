#!/bin/bash
set -euo pipefail

# Keep the monitor and local analysis in the scheduler's process group.
experiment=/groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02
policy="$experiment/overnight_policy_2026-11-29"
evidence="$experiment/verifier_evidence_2026-11-29"
index="$experiment/goal_evidence_continuation_2026-11-29"
python_bin=/users/yzhou25/miniconda3/bin/python3
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH="/opt/sge/bin/lx-amd64:$PATH"
cd "$policy"
echo "Observer job ${JOB_ID:-local} on $(hostname), $(date -u)"
"$python_bin" -B "$evidence/future_credit.py" selftest
"$python_bin" -B "$evidence/full_tables_follow.py" check
"$python_bin" -B "$policy/hourly_watch.py" --run &
monitor=$!
"$python_bin" -B "$evidence/future_credit.py" run &
credit=$!
"$python_bin" -B "$evidence/full_tables_follow.py" run &
tables=$!
"$python_bin" -B "$index/follow_index.py" run &
indexer=$!
code=0
for pid in "$monitor" "$credit" "$tables" "$indexer"; do
    wait "$pid" || code=1
done
exit "$code"
