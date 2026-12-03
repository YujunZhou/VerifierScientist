#!/usr/bin/env bash
# rollout5_2026-11-24: adaptive arm, 5 training rollouts per task, 4 GPUs (3 trainer + 1 sglang worker).
# Runs the approved config directly; `cli run` refuses to start unless
# training_approval.json carries the manifest of training_config.json.
set -euo pipefail
ROOT=/groups/xzhang33/tguo2taicheng
EXP="$ROOT/VerifierScientist/experiments/guidance_rl_2026-11-02"
OUT="$EXP/rollout5_2026-11-24"
PY="$ROOT/envs/uv-python/cpython-3.11.17-linux-x86_64-gnu/bin/python3.11"
SITE="$ROOT/envs/verl08/lib/python3.11/site-packages"

export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export GUIDANCE_PROJECT_ROOT="$ROOT" HARNESSAUDIT_ROOT="$ROOT/HarnessAudit-main"
export PYTHONPATH="$OUT/code_v5:$SITE"
# The fixture repositories belong to another account; without this git refuses
# to read them ("dubious ownership") and the fixture check fails.
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="$EXP/fixtures/*"
# Ray on the 64-core a100/h100 nodes: patient agent registration plus a warm import cache.
export RAY_agent_register_timeout_ms=600000

# This cluster's scheduler reports the granted cards as SGE_HGR_gpu_card="gpu0 gpu1 gpu2 gpu3"
# and leaves CUDA_VISIBLE_DEVICES unset; `cli run` requires the explicit list (job 1812085 died on this).
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && [ -n "${SGE_HGR_gpu_card:-}" ]; then
  CUDA_VISIBLE_DEVICES=$(echo "$SGE_HGR_gpu_card" | tr -s ' ' '\n' | sed 's/^gpu//' | paste -sd, -)
  export CUDA_VISIBLE_DEVICES
fi

echo "job $JOB_ID on $(hostname) at $(date -Is); CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader || true
"$PY" -B -c "import ray, ray.dashboard.agent" || true

exec "$PY" -B -u -m guidance_rl.cli run --config "$OUT/training_config.json" --approval "$OUT/training_approval.json"
