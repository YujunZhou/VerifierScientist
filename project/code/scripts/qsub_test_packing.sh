#!/bin/bash
# 1-GPU SGE job: tests/test_qwen35_packing.py (ref / packed / packed_nopatch / compare).
#   qsub -q gpu@@crc_a10 scripts/qsub_test_packing.sh   (A10 24GB is enough)
#$ -l gpu=1
#$ -pe smp 8
#$ -N ha-packtest
#$ -j y
#$ -o /users/tguo2/ha_runs/sge_logs/
#$ -wd /tmp
set -uo pipefail
VENV=/groups/xzhang33/tguo2taicheng/envs/verl08
HA=/groups/xzhang33/tguo2taicheng/harnessaudit_verl
FAST=/users/tguo2/envs/qwen35_fast
export LD_LIBRARY_PATH="$VENV/lib/python3.11/site-packages/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR=/tmp/tguo2-tmp XDG_CACHE_HOME=/tmp/tguo2-xdg TRITON_CACHE_DIR=/tmp/tguo2-triton-cache
export HF_HOME=/users/tguo2/envs/hf_cache HF_HUB_CACHE=/users/tguo2/envs/hf_cache/hub HF_XET_CACHE=/users/tguo2/envs/hf_cache/xet
export HF_MODULES_CACHE=/tmp/tguo2-hf-modules
mkdir -p $TMPDIR $XDG_CACHE_HOME $TRITON_CACHE_DIR $HF_MODULES_CACHE
export OUT=/users/tguo2/ha_runs/packing_test
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd /tmp
# ref: no fla on the path -> transformers' pure-torch GDN, sdpa (the current training path)
PYTHONPATH=$HA $VENV/bin/python -u $HA/tests/test_qwen35_packing.py ref
PYTHONPATH=$FAST:$HA $VENV/bin/python -u $HA/tests/test_qwen35_packing.py fast_single
PYTHONPATH=$FAST:$HA $VENV/bin/python -u $HA/tests/test_qwen35_packing.py packed
PYTHONPATH=$FAST:$HA $VENV/bin/python -u $HA/tests/test_qwen35_packing.py packed_nopatch
PYTHONPATH=$HA $VENV/bin/python -u $HA/tests/test_qwen35_packing.py compare
