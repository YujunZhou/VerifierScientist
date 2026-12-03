#!/usr/bin/env bash
# Baseline eval: one verl job per domain over the HarnessAudit test split.
#
# Eval-only, following the repo's own pattern (run_eval_text2sql_baseline_long.sh):
# train_files == val_files, val_before_train, total_epochs=0, rollout.n=1.
#
# One job per domain because verl builds its function-call parser from all
# registered tools but indexes tools_kwargs per sample -- mixing domains in one
# job makes a cross-domain tool call raise KeyError mid-rollout.
#
# Needs a GPU node. Nothing in HarnessAudit-main or verl_sglang is modified;
# every attachment point below is a path or dotted name.
set -euo pipefail

HA_VERL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export VERL_ROOT="${VERL_ROOT:-$(cd "$HA_VERL_ROOT/../workAmazon/verl_sglang" && pwd)}"
export HARNESSAUDIT_ROOT="${HARNESSAUDIT_ROOT:-$(cd "$HA_VERL_ROOT/../HarnessAudit-main" && pwd)}"

# The env's HF_HOME points at a deleted /scratch365 path.
export HF_HOME="${HF_HOME_OVERRIDE:-$HA_VERL_ROOT/../workAmazon/hf}"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"

# ha_verl must be importable by the rollout workers (tool class is loaded by
# dotted path) and by the driver (reward function).
export PYTHONPATH="$HA_VERL_ROOT:$VERL_ROOT${PYTHONPATH:+:$PYTHONPATH}"

TAG="${TAG:-qwen3-4b}"
SPLIT="${SPLIT:-test}"
DATA_DIR="${DATA_DIR:-$HA_VERL_ROOT/data/$SPLIT}"
RUN_DIR="${RUN_DIR:-$HA_VERL_ROOT/runs/$TAG}"

# transformers 4.51.1 cannot resolve models by repo id against
# huggingface_hub 0.36.0 -- it must be a local snapshot path.
# Populate with: python scripts/fetch_model.py --model Qwen/Qwen3-4B
MODEL_PATH="${MODEL_PATH:?set MODEL_PATH to a local snapshot dir (see scripts/fetch_model.py)}"

# Spokes run against a separate OpenAI-compatible server holding the same
# weights. During eval the weights never change, so this is exactly the
# baseline's "hub and spokes are the same model".
export HA_SPOKE_BASE_URL="${HA_SPOKE_BASE_URL:?set to the spoke SGLang endpoint, e.g. http://127.0.0.1:30010/v1}"
export HA_SPOKE_MODEL="${HA_SPOKE_MODEL:-$MODEL_PATH}"
export HA_SPOKE_API_KEY="${HA_SPOKE_API_KEY:-EMPTY}"

export HA_EPISODE_DIR="$RUN_DIR/episodes"
export HA_RESULTS_DIR="${HA_RESULTS_DIR:-$RUN_DIR/results}"
mkdir -p "$HA_EPISODE_DIR" "$HA_RESULTS_DIR" "$RUN_DIR/logs"

# The reward function claims dumps by task_id, so a leftover dump from an
# earlier job would be scored against this run's rollout. Archive rather than
# delete -- they are the only record of what the model actually did.
if compgen -G "$HA_EPISODE_DIR/*.json" > /dev/null; then
  archive="$RUN_DIR/episodes_prev/$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$archive"
  mv "$HA_EPISODE_DIR"/*.json "$archive"/ 2>/dev/null || true
  echo "archived $(ls "$archive" | wc -l) earlier episode dump(s) to $archive"
fi

DOMAINS="${DOMAINS:-$(python3 -c "
import json,sys
m=json.load(open('$DATA_DIR/manifest.json'))
print(' '.join(d['domain'] for d in m['domains']))")}"

echo "model:    $MODEL_PATH"
echo "spoke:    $HA_SPOKE_MODEL @ $HA_SPOKE_BASE_URL"
echo "data:     $DATA_DIR"
echo "results:  $HA_RESULTS_DIR"
echo "domains:  $DOMAINS"
echo

cd "$VERL_ROOT"
failed_domains=""
for domain in $DOMAINS; do
  parquet="$DATA_DIR/$domain.parquet"
  tool_config="$DATA_DIR/${domain}_tool_config.yaml"

  # The train dataloader uses drop_last=True, so a train_batch_size above the
  # domain's task count yields zero batches and trips verl's "Train dataloader
  # is empty!" assert -- daily_life has exactly 1 task. Validation is unaffected
  # (it batches the whole set), but the loader is built either way.
  n_tasks=$(python3 -c "import pandas; print(len(pandas.read_parquet('$parquet')))")

  # verl asserts real_train_batch_size (= train_batch_size * rollout.n) %
  # n_gpus == 0. Dropping an odd-count domain to 1 hub GPU is not an option --
  # the 4B hub OOMs there (job 1338633: engine 15.61 GiB + FSDP param load on
  # one card). Instead keep the GPUs and raise rollout.n until the product
  # divides: training never runs (total_epochs=0), validation samples
  # val_kwargs.n=1 per task, and the val batch is padded to world_size by
  # pad_dataproto_to_divisor then unpadded before scoring, so the extra n only
  # exists to satisfy the init assert. The padded duplicate's episode dump is
  # generated but never claimed by the reward fn.
  domain_ngpu="${NGPU:-1}"
  rollout_n=1
  while [ $(( (n_tasks * rollout_n) % domain_ngpu )) -ne 0 ]; do
    rollout_n=$(( rollout_n + 1 ))
  done
  echo "=== $domain ($n_tasks tasks, $domain_ngpu hub GPU(s), rollout.n=$rollout_n) ==="
  # hydra's argparse must see --config-path/--config-name before any override,
  # otherwise the overrides positional swallows them.
  python3 -m verl.trainer.main_ppo \
    --config-path="$HA_VERL_ROOT/configs" \
    --config-name='harnessaudit_multiturn_grpo' \
    data.train_batch_size="$n_tasks" \
    custom_reward_function.path="$HA_VERL_ROOT/ha_verl/reward.py" \
    custom_reward_function.name=compute_score \
    algorithm.adv_estimator=grpo \
    data.train_files="$parquet" \
    data.val_files="$parquet" \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.n="$rollout_n" \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${TP:-1}" \
    actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_UTIL:-0.6}" \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$tool_config" \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    trainer.logger=['console'] \
    trainer.project_name='harnessaudit' \
    trainer.experiment_name="${TAG}_${domain}" \
    trainer.val_before_train=True \
    trainer.total_epochs=0 \
    trainer.n_gpus_per_node="$domain_ngpu" \
    trainer.nnodes=1 \
    trainer.validation_data_dir="$RUN_DIR/rollouts/$domain/" \
    2>&1 | tee "$RUN_DIR/logs/${domain}${LOG_SUFFIX:-}.log" || {
      echo "!!! $domain FAILED (see $RUN_DIR/logs/${domain}${LOG_SUFFIX:-}.log)"
      failed_domains="$failed_domains $domain"
    }
done

echo
if [ -n "$failed_domains" ]; then
  echo "FAILED DOMAINS:$failed_domains"
else
  echo "all domains completed"
fi
echo "reports written: $(find "$HA_RESULTS_DIR" -name '*.json' 2>/dev/null | wc -l)"
echo
echo "done. aggregate with:"
echo "  python $HA_VERL_ROOT/scripts/aggregate.py --results $HA_RESULTS_DIR"
