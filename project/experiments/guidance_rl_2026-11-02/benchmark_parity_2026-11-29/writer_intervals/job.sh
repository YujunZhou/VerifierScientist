#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cd /groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02/benchmark_parity_2026-11-29/writer_intervals
exec /users/yzhou25/miniconda3/bin/python3 -B -u run.py run
