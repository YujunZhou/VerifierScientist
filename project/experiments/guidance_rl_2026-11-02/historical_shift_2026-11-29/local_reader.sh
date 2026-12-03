#!/bin/bash
set -euo pipefail
root=/groups/xzhang33/tguo2taicheng
experiment="$root/VerifierScientist/experiments/guidance_rl_2026-11-02/historical_shift_2026-11-29"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${NSLOTS:-4}" MKL_NUM_THREADS="${NSLOTS:-4}" OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
cd "$experiment"
python_bin=/users/yzhou25/miniconda3/bin/python3
"$python_bin" -B -u local_reader.py
"$python_bin" -B -u score_local_reader.py
