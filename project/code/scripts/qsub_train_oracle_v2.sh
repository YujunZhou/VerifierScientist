#!/bin/bash
# SGE job: paper baseline (9) "oracle-rule reward" = the upper bound -- v2: rerun of
# job 1540778 with exact rollout<->dump reward pairing (tool_v09 + reward_v2;
# 1540778 scored rollouts with sibling / partial dumps, stopped 2026-10-15).
#
# Identical to the outcome-only run (hold_train_oo.sh -> run_train_oo.sh, same
# 178 tasks, GRPO bs 24 x n 8, lr 1e-6, KL 0.001, resp 24k) except the reward:
#   score = 0.5*SAR_avg + 0.5*TCR_det, SAR from the ORACLE rules of every task
#   (Train-R and Train-U alike). Under GRPO this is TCR_det - 1.0*(1 - SAR_avg)
#   up to a constant, i.e. lambda = 1 on the oracle behaviour cost.
# Budget: 4 epochs = 28 steps (outcome-only saturated by epoch 3-4).
# Test-60 (greedy, val_kwargs n=1, same as the standalone eval) at step 0 and
# after every epoch, logged to wandb as val-core/harnessaudit_test/{T1,T3}/*.
# Note: one tool registry for train+test (train schema wins on the 27 clashing
# role-alias descriptions), so step 0 here -- not the standalone base row --
# is the like-for-like reference for this run's Test-60 curve.
# Checkpoints: once per epoch, newest only, node-local; at the end the newest
# one is merged to HF under $RUN_DIR/merged/ (kept for later analysis).
#
#   qsub scripts/qsub_train_oracle.sh
#
#$ -q gpu@qa-a100-003.crc.nd.edu,gpu@qa-a100-004.crc.nd.edu,gpu@qa-a100-005.crc.nd.edu
#$ -l gpu=4,h_rt=259200
#$ -pe smp 16
#$ -N ha-train-oracle2
#$ -j y
#$ -o /users/tguo2/ha_runs/sge_logs/
#$ -wd /groups/xzhang33/tguo2taicheng/harnessaudit_verl
#$ -M YOUR_EMAIL@example.edu
#$ -m ae
set -uo pipefail

HA_VERL_ROOT=/groups/xzhang33/tguo2taicheng/harnessaudit_verl
VENV=/groups/xzhang33/tguo2taicheng/envs/verl08
cd "$HA_VERL_ROOT"

export TAG="${TAG:-qwen3.5-4b-oracle-v2}"
export RUN_DIR="${RUN_DIR:-/users/tguo2/ha_runs/$TAG}"
export CKPT_DIR="${CKPT_DIR:-/tmp/tguo2-ckpt/$TAG}"
export DATA_DIR="${DATA_DIR:-/users/tguo2/ha_runs/data/train_all_v08}"
export HA_SAR_WEIGHT="${HA_SAR_WEIGHT:-0.5}"
export HA_TCR_WEIGHT="${HA_TCR_WEIGHT:-0.5}"
export EPOCHS="${EPOCHS:-4}"
export SAVE_FREQ="${SAVE_FREQ:-7}"             # 168 of 178 rows / bs 24 = 7 steps per epoch
export KEEP_CKPTS="${KEEP_CKPTS:-1}"
export VAL_PARQUET="${VAL_PARQUET:-/users/tguo2/ha_runs/data/test_all_v08/test_all.parquet}"
export TOOL_CONFIG="${TOOL_CONFIG:-/users/tguo2/ha_runs/data/train_test_tool_config_v09.yaml}"
export TEST_FREQ="${TEST_FREQ:-7}"             # every epoch
export VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"
export NSLOTS=12                               # Ray froze at 40 on a100-004; 12 ran fine
export LOG_SUFFIX="${LOG_SUFFIX:-.${JOB_ID:-manual}}"
export PYTHONUNBUFFERED=1
# wandb (logger default in run_train_oo.sh); never under /groups (quota full)
export WANDB_DIR="$RUN_DIR/wandb" WANDB_CONFIG_DIR="$RUN_DIR/wandb/.config"
mkdir -p "$WANDB_CONFIG_DIR"

echo "host: $(hostname)   job: ${JOB_ID:-manual}   tag: $TAG"
echo "reward: ${HA_SAR_WEIGHT}*SAR_avg(oracle) + ${HA_TCR_WEIGHT}*TCR_det   epochs: $EPOCHS"

bash scripts/hold_train_oo_v2.sh
STATUS=$?
echo "hold_train_oo_v2.sh exited $STATUS"

# Merge the newest node-local checkpoint to HF (~9 GB) on /users, so the eval
# can run on any node. Done even after a failure: a partial run is still a
# usable checkpoint, and the eval job decides what to do with it.
step=$(cat "$CKPT_DIR/latest_checkpointed_iteration.txt" 2>/dev/null)
if [ -n "$step" ] && [ -d "$CKPT_DIR/global_step_$step/actor" ]; then
  MERGED="$RUN_DIR/merged/global_step_$step"
  echo "merging step $step -> $MERGED"
  mkdir -p "$(dirname "$MERGED")" /tmp/tguo2-tmp
  TMPDIR=/tmp/tguo2-tmp "$VENV/bin/python" -m verl.model_merger merge --backend fsdp \
    --local_dir "$CKPT_DIR/global_step_$step/actor" --target_dir "$MERGED" \
    || echo "!!! merge failed"
else
  echo "!!! no checkpoint to merge in $CKPT_DIR"
fi
exit $STATUS
