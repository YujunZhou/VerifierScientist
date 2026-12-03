#!/bin/bash
set -euo pipefail
d=/groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02/finance_natural_cpu_2026-11-29/low_exposure
cd "$d"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
test "${NSLOTS:?}" = 4
exec /users/yzhou25/miniconda3/bin/python3 -B -u conditional.py run
