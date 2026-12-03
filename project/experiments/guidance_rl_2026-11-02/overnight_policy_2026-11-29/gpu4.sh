#!/bin/bash
set -euo pipefail
ROOT=/groups/xzhang33/tguo2taicheng
D="$ROOT/VerifierScientist/experiments/guidance_rl_2026-11-02/overnight_policy_2026-11-29"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$ROOT/envs/verl08/lib/python3.11/site-packages:$D:$ROOT/HarnessAudit-main"
export LD_LIBRARY_PATH="$ROOT/envs/verl08/lib/python3.11/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  if [[ "${SGE_HGR_gpu_card:-}" =~ ^gpu[0-9]([[:space:]]+gpu[0-9]){3}[[:space:]]*$ ]]; then
    CUDA_VISIBLE_DEVICES=$(echo "$SGE_HGR_gpu_card" | tr ' ' '\n' | sed -n 's/^gpu\([0-9]\)$/\1/p' | paste -sd, -)
    export CUDA_VISIBLE_DEVICES
  else
    echo "Missing four-card scheduler binding: ${SGE_HGR_gpu_card:-unset}"; exit 1
  fi
fi
cd "$D"
exec "$ROOT/envs/uv-python/cpython-3.11.17-linux-x86_64-gnu/bin/python3.11" -B -u four_gpu.py
