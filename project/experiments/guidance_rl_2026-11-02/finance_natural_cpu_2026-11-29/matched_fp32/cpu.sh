#!/bin/bash
set -euo pipefail
cd /groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02/finance_natural_cpu_2026-11-29/matched_fp32
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
test "${NSLOTS:?}" = 4
exec /users/yzhou25/miniconda3/bin/python3 -B -u run.py run
