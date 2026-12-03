#!/bin/bash
# Ask SGE which GPUs it actually allocated. Seconds to run; no model load.
#$ -q gpu@@lucy_a40
#$ -l gpu=2
#$ -pe smp 4
#$ -N ha-probe
#$ -j y
#$ -o logs/
#$ -wd /groups/xzhang33/tguo2taicheng/harnessaudit_verl
echo "host: $(hostname)"
echo "--- SGE/CUDA env ---"
env | grep -iE "^SGE_|^CUDA|GPU" | sort
echo "--- nvidia-smi ---"
nvidia-smi --query-gpu=index,uuid,memory.total,memory.used --format=csv,noheader
echo "--- compute procs ---"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader
