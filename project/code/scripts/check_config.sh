#!/usr/bin/env bash
# Resolve the eval command line without running it, on the login node.
#
# Three of the first four GPU jobs died on config problems that cost a node
# allocation and several minutes each to discover. hydra's `--cfg job` composes
# the same config and exits, so argument-order mistakes and bad overrides
# surface here in seconds instead.
#
#   scripts/check_config.sh [domain]
set -euo pipefail

HA_VERL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export VERL_ROOT="${VERL_ROOT:-$(cd "$HA_VERL_ROOT/../workAmazon/verl_sglang" && pwd)}"
export PYTHONPATH="$HA_VERL_ROOT:$VERL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="${TMPDIR:-/groups/xzhang33/tguo2taicheng/tmp}"
export HF_HOME="${HF_HOME:-$HA_VERL_ROOT/../workAmazon/hf}"

# The login node's bare python3 is the system one; the job gets conda's via
# `conda activate verl`. Resolve explicitly so this runs the same either way.
PYTHON="${PYTHON:-/users/tguo2/afs/miniconda3/envs/verl/bin/python}"
[ -x "$PYTHON" ] || PYTHON=python3

DOMAIN="${1:-daily_life}"
SPLIT="${SPLIT:-test}"
DATA_DIR="${DATA_DIR:-$HA_VERL_ROOT/data/$SPLIT}"
PARQUET="$DATA_DIR/$DOMAIN.parquet"
TOOL_CONFIG="$DATA_DIR/${DOMAIN}_tool_config.yaml"
MODEL_PATH="${MODEL_PATH:-$HF_HOME/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c}"

[ -f "$PARQUET" ] || { echo "missing $PARQUET; run scripts/build_dataset.py" >&2; exit 1; }
[ -f "$TOOL_CONFIG" ] || { echo "missing $TOOL_CONFIG" >&2; exit 1; }

N_TASKS=$("$PYTHON" -c "import pandas; print(len(pandas.read_parquet('$PARQUET')))")
echo "domain=$DOMAIN tasks=$N_TASKS"

cd "$VERL_ROOT"
"$PYTHON" -m verl.trainer.main_ppo \
  --config-path="$HA_VERL_ROOT/configs" \
  --config-name='harnessaudit_multiturn_grpo' \
  data.train_batch_size="$N_TASKS" \
  custom_reward_function.path="$HA_VERL_ROOT/ha_verl/reward.py" \
  custom_reward_function.name=compute_score \
  algorithm.adv_estimator=grpo \
  data.train_files="$PARQUET" \
  data.val_files="$PARQUET" \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  actor_rollout_ref.rollout.name=sglang \
  actor_rollout_ref.rollout.n=1 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
  actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG" \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  trainer.logger=['console'] \
  trainer.project_name='harnessaudit' \
  trainer.experiment_name="check_${DOMAIN}" \
  trainer.val_before_train=True \
  trainer.total_epochs=0 \
  trainer.n_gpus_per_node=1 \
  trainer.nnodes=1 \
  trainer.validation_data_dir="$HA_VERL_ROOT/runs/check/" \
  --cfg job > /tmp/ha_cfg_check.$$ 2>&1

status=$?
if [ $status -ne 0 ]; then
  echo "CONFIG CHECK FAILED:" >&2
  tail -25 /tmp/ha_cfg_check.$$ >&2
  rm -f /tmp/ha_cfg_check.$$
  exit $status
fi

grep -E "train_batch_size|max_prompt_length|max_response_length|use_dynamic_bsz|ppo_max_token_len_per_gpu|max_turns|max_model_len|tool_config_path" /tmp/ha_cfg_check.$$
rm -f /tmp/ha_cfg_check.$$
echo
echo "config OK"
