#!/bin/bash
set -euo pipefail
d=/groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02/finance_natural_cpu_2026-11-29
cd "$d"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=/users/yzhou25/miniconda3/bin/python3
echo "Finance local policy CPU job ${JOB_ID:?} with ${NSLOTS:?} slots on $(hostname)"
test "$NSLOTS" = 4
"$py" -B score.py freeze
"$py" -B control.py
trap '"$py" -B score.py report' EXIT
"$py" -B -u natural.py batch --threads 4
