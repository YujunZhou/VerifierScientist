#!/bin/bash
# SGE job: Test-60 eval of the newest merged checkpoint of a training run
# (protocol = qsub_eval_oo.sh, run as-is: hub = trained ckpt, spoke = base).
# The step is resolved when the job STARTS, so it can wait behind the
# training job with -hold_jid.
#
#   qsub -hold_jid <train job> -v TRAIN_TAG=qwen3.5-4b-oracle scripts/qsub_eval_merged.sh
#
#$ -q gpu@qa-a100-003.crc.nd.edu,gpu@qa-a100-004.crc.nd.edu,gpu@qa-a100-005.crc.nd.edu
#$ -l gpu=4
#$ -pe smp 16
#$ -N ha-eval-merged
#$ -j y
#$ -o /users/tguo2/ha_runs/sge_logs/
#$ -wd /groups/xzhang33/tguo2taicheng/harnessaudit_verl
#$ -M YOUR_EMAIL@example.edu
#$ -m ae
set -uo pipefail

HA_VERL_ROOT=/groups/xzhang33/tguo2taicheng/harnessaudit_verl
cd "$HA_VERL_ROOT"

TRAIN_TAG="${TRAIN_TAG:?pass TRAIN_TAG with qsub -v}"
MERGED=$(ls -d /users/tguo2/ha_runs/$TRAIN_TAG/merged/global_step_* 2>/dev/null | sort -t_ -k3 -n | tail -1)
if [ -z "$MERGED" ] || [ ! -f "$MERGED/config.json" ]; then
  echo "FATAL: no merged checkpoint under /users/tguo2/ha_runs/$TRAIN_TAG/merged" >&2
  exit 1
fi
step="${MERGED##*_}"
export MODEL_PATH="$MERGED"
export TAG="${TAG:-$TRAIN_TAG-eval-s$step}"
echo "eval: MODEL_PATH=$MODEL_PATH TAG=$TAG"
exec bash scripts/qsub_eval_oo.sh
