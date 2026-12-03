#!/bin/bash
#$ -N guidance_code_alignment
#$ -pe smp 4
#$ -l h_rt=02:00:00
#$ -cwd
#$ -j y
set -euo pipefail
export PYTHONPATH=/groups/xzhang33/tguo2taicheng/envs/verl08/lib/python3.11/site-packages:/groups/xzhang33/tguo2taicheng/harnessaudit_verl
export PYTHONDONTWRITEBYTECODE=1
exec /groups/xzhang33/tguo2taicheng/envs/uv-python/cpython-3.11.17-linux-x86_64-gnu/bin/python3.11 -u /groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02/review_followup_2026-11-03/run_code_alignment_probe.py --run
