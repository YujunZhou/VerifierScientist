#!/bin/bash
set -eu
ROOT=/groups/xzhang33/tguo2taicheng
D="$ROOT/VerifierScientist/experiments/guidance_rl_2026-11-02/overnight_policy_2026-11-29"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$ROOT/envs/verl08/lib/python3.11/site-packages:$D"
export LD_LIBRARY_PATH="$ROOT/envs/verl08/lib/python3.11/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    case "${SGE_HGR_gpu_card:-}" in
        gpu[0-9]) export CUDA_VISIBLE_DEVICES="${SGE_HGR_gpu_card#gpu}" ;;
        *) echo 'No unambiguous single GPU scheduler assignment'; exit 1 ;;
    esac
fi
"$ROOT/envs/uv-python/cpython-3.11.17-linux-x86_64-gnu/bin/python3.11" -B -u "$D/qwen_features.py"
