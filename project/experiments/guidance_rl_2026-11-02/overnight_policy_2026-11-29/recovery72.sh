#!/bin/bash
set -euo pipefail
d=/groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02/overnight_policy_2026-11-29
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH="/opt/sge/bin/lx-amd64:$PATH"
cd "$d"
exec /users/yzhou25/miniconda3/bin/python3 -B recovery72.py run
