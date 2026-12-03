#!/usr/bin/env bash
set -euo pipefail
ROOT=/groups/xzhang33/tguo2taicheng
OUT="$ROOT/VerifierScientist/experiments/guidance_rl_2026-11-02/adaptive28_2026-11-04"
export PYTHONDONTWRITEBYTECODE=1
exec "$ROOT/envs/uv-python/cpython-3.11.17-linux-x86_64-gnu/bin/python3.11" -B -u "$OUT/queue_bootstrap.py"
