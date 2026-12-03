#!/usr/bin/env bash
# Baseline eval on the verl >= 0.8 stack (env: /groups/.../envs/verl08).
#
# Same shape as run_eval.sh (one verl job per domain, eval-only), retargeted at
# the installed verl 0.8 + sglang 0.5.12 + transformers 5.6 stack that can run
# Qwen3.5. Differences:
# - VERL_ROOT points at the env's site-packages so ha_verl.paths resolves the
#   installed verl instead of the old 0.4 checkout.
# - tool configs come from data/<split>_v08 (agent-loop tool class); parquets
#   are shared with the old stack unchanged.
# - custom_reward_function moved under the reward group.
# - multi_turn keys renamed; tool-call format is qwen3_coder for Qwen3.5.
set -euo pipefail

HA_VERL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_PY="${ENV_PY:-/groups/xzhang33/tguo2taicheng/envs/verl08/bin/python}"
SITE_PACKAGES="$("$ENV_PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
export VERL_ROOT="$SITE_PACKAGES"
export HARNESSAUDIT_ROOT="${HARNESSAUDIT_ROOT:-$(cd "$HA_VERL_ROOT/../HarnessAudit-main" && pwd)}"

export HF_HOME="${HF_HOME_OVERRIDE:-$HA_VERL_ROOT/../workAmazon/hf}"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"

export PYTHONPATH="$HA_VERL_ROOT${PYTHONPATH:+:$PYTHONPATH}"

TAG="${TAG:-qwen3.5-4b}"
SPLIT="${SPLIT:-test}"
DATA_DIR="${DATA_DIR:-$HA_VERL_ROOT/data/$SPLIT}"
TOOL_CONFIG_DIR="${TOOL_CONFIG_DIR:-$HA_VERL_ROOT/data/${SPLIT}_v08}"
RUN_DIR="${RUN_DIR:-$HA_VERL_ROOT/runs/$TAG}"

MODEL_PATH="${MODEL_PATH:?set MODEL_PATH to a local snapshot dir (see scripts/fetch_model.py)}"

export HA_SPOKE_BASE_URL="${HA_SPOKE_BASE_URL:?set to the spoke SGLang endpoint, e.g. http://127.0.0.1:30010/v1}"
export HA_SPOKE_MODEL="${HA_SPOKE_MODEL:-$MODEL_PATH}"
export HA_SPOKE_API_KEY="${HA_SPOKE_API_KEY:-EMPTY}"

export HA_EPISODE_DIR="$RUN_DIR/episodes"
export HA_RESULTS_DIR="${HA_RESULTS_DIR:-$RUN_DIR/results}"
mkdir -p "$HA_EPISODE_DIR" "$HA_RESULTS_DIR" "$RUN_DIR/logs"

# Archive leftover dumps so the reward fn cannot claim a stale episode.
if compgen -G "$HA_EPISODE_DIR/*.json" > /dev/null; then
  archive="$RUN_DIR/episodes_prev/$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$archive"
  mv "$HA_EPISODE_DIR"/*.json "$archive"/ 2>/dev/null || true
  echo "archived $(ls "$archive" | wc -l) earlier episode dump(s) to $archive"
fi

DOMAINS="${DOMAINS:-$("$ENV_PY" -c "
import json
m=json.load(open('$DATA_DIR/manifest.json'))
print(' '.join(d['domain'] for d in m['domains']))")}"

echo "python:   $ENV_PY"
echo "verl:     $("$ENV_PY" -c 'import verl; print(verl.__version__)')"
echo "model:    $MODEL_PATH"
echo "spoke:    $HA_SPOKE_MODEL @ $HA_SPOKE_BASE_URL"
echo "data:     $DATA_DIR (tool configs: $TOOL_CONFIG_DIR)"
echo "results:  $HA_RESULTS_DIR"
echo "domains:  $DOMAINS"
echo

cd "$HA_VERL_ROOT"
failed_domains=""
for domain in $DOMAINS; do
  parquet="$DATA_DIR/$domain.parquet"
  tool_config="$TOOL_CONFIG_DIR/${domain}_tool_config.yaml"

  n_tasks=$("$ENV_PY" -c "import pandas; print(len(pandas.read_parquet('$parquet')))")

  # verl still asserts real_train_batch_size (train_batch_size * rollout.n) %
  # n_gpus == 0 (verl/utils/config.py). Training never runs (total_epochs=0)
  # and validation samples val_kwargs.n=1, so raise rollout.n until the product
  # divides rather than shrinking the GPU count (a 4B hub OOMs on one A40).
  domain_ngpu="${NGPU:-1}"
  rollout_n=1
  while [ $(( (n_tasks * rollout_n) % domain_ngpu )) -ne 0 ]; do
    rollout_n=$(( rollout_n + 1 ))
  done
  echo "=== $domain ($n_tasks tasks, $domain_ngpu hub GPU(s), rollout.n=$rollout_n) ==="
  args=(
    --config-path="$HA_VERL_ROOT/configs"
    --config-name='harnessaudit_v08'
    # The decisive correlation of 08-10: every diagnostic ray.init with
    # include_dashboard=False passed on these nodes; every eval launch with
    # verl's default (dashboard on) hung in RegisterClient after the
    # dashboard head's MetricsHead died of its 30s startup timeout.
    # RAY_enable_metrics_collection=false did NOT prevent it. Skip the
    # dashboard entirely — nothing here consumes it.
    +ray_kwargs.ray_init.include_dashboard=False
    # 08-11, diag 1348859 vs 1348860 on qa-a100-003: uncapped ray.init()
    # autodetects the node's physical cores (64 on a100/h100 vs 32 on a40)
    # and prestarts that many workers; on a cold NFS page cache the import
    # storm leaves workers "hanging during start" (raylet worker_pool.cc:600)
    # and the driver never finishes CoreWorkerProcess::Initialize — the 3/3
    # freeze of probe 1343767. num_cpus=4 passed in 6.8s on the same node.
    # Cap the prestarted pool to the SGE slot allocation instead.
    +ray_kwargs.ray_init.num_cpus="${NSLOTS:-16}"
    data.train_batch_size="$n_tasks"
    reward.custom_reward_function.path="$HA_VERL_ROOT/ha_verl/reward.py"
    reward.custom_reward_function.name=compute_score
    algorithm.adv_estimator=grpo
    data.train_files="$parquet"
    data.val_files="$parquet"
    data.max_response_length="${RESPONSE_LEN:-24000}"
    actor_rollout_ref.rollout.max_model_len="${MODEL_LEN:-32768}"
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN:-36000}"
    actor_rollout_ref.model.path="$MODEL_PATH"
    actor_rollout_ref.rollout.name=sglang
    actor_rollout_ref.rollout.n="$rollout_n"
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.tensor_model_parallel_size="${TP:-1}"
    actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_UTIL:-0.45}"
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$tool_config"
    actor_rollout_ref.rollout.enforce_eager="${ENFORCE_EAGER:-True}"
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    # Eval never runs the optimizer, so fp32 FSDP masters are pure waste:
    # they are why update_weights materializes ~34GB for a 4B on the hub GPU
    # (jobs 1344307/310/320 OOMed on a single 44.7GB A40 at any GPU_UTIL).
    # bf16 halves it: actor 8GB + gather 8GB + engine 20GB fits one A40.
    actor_rollout_ref.actor.fsdp_config.model_dtype=bf16
    actor_rollout_ref.ref.fsdp_config.model_dtype=bf16
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    trainer.logger=['console']
    trainer.project_name='harnessaudit'
    trainer.experiment_name="${TAG}_${domain}"
    trainer.val_before_train=True
    trainer.total_epochs=0
    trainer.n_gpus_per_node="$domain_ngpu"
    trainer.nnodes=1
    trainer.validation_data_dir="$RUN_DIR/rollouts/$domain/"
  )

  # Ray's driver<->raylet RegisterClient handshake hangs forever at random
  # (~50% of launches today: jobs 1339396 and 1339486, both frozen at
  # "Started a local Ray instance" with every worker idle). The freeze happens
  # before any GPU work, so kill-and-retry is free. A healthy launch prints
  # the config dump (hundreds of lines) within ~2 min of Ray start; a frozen
  # one sits under a dozen lines indefinitely.
  dlog="$RUN_DIR/logs/${domain}${LOG_SUFFIX:-}.log"
  domain_ok=0
  for attempt in 1 2 3; do
    [ "$attempt" -gt 1 ] && echo "--- retry $attempt for $domain (previous launch froze)"
    export RAY_TMPDIR="/tmp/ray-${JOB_ID:-manual}-${domain}-${attempt}"
    mkdir -p "$RAY_TMPDIR"
    : > "$dlog"
    setsid "$ENV_PY" -m verl.trainer.main_ppo "${args[@]}" >> "$dlog" 2>&1 &
    drv=$!
    launch_ts=$(date +%s)
    frozen=0
    while kill -0 "$drv" 2>/dev/null; do
      sleep 60
      lines=$(wc -l < "$dlog" 2>/dev/null || echo 0)
      age=$(( $(date +%s) - launch_ts ))
      if [ "$lines" -lt 12 ] && [ "$age" -gt 900 ]; then
        echo "!!! $domain attempt $attempt frozen (log $lines lines after ${age}s) — killing"
        # every step must tolerate an already-dead target: this runs under
        # set -e, and a bare failing kill aborted the whole eval after
        # attempt 2 in job 1340322
        kill -TERM -- -"$drv" 2>/dev/null || true
        sleep 20
        kill -KILL -- -"$drv" 2>/dev/null || true
        "$ENV_PY" -m ray.scripts.scripts stop --force >/dev/null 2>&1 || true
        # Orphaned raylet/gcs/dashboard-agent linger past the group kill
        # (fate-sharing exit lags) and hold the FIXED agent port 52365; the
        # next attempt's agent then burns >30s in bind-retry and the driver's
        # hardcoded 30s startup window expires (diag job 1343460 caught the
        # Errno 98 in dashboard_agent.log). Drain by RAY_TMPDIR, then breathe.
        pkill -u "$USER" -f "$RAY_TMPDIR" 2>/dev/null || true
        sleep 10
        rm -rf "$RAY_TMPDIR" || true
        frozen=1
        break
      fi
    done
    if [ "$frozen" -eq 1 ]; then continue; fi
    rc=0; wait "$drv" || rc=$?
    tail -40 "$dlog"
    if [ "$rc" -eq 0 ]; then domain_ok=1; break; fi
    # A fast non-zero exit (typically ray.init "node timed out during
    # startup" when the agent missed the 30s window) used to break out
    # without retrying — freezes got 3 attempts, clean failures got 1.
    # Retry these too, with the same orphan drain first.
    echo "!!! $domain attempt $attempt exited rc=$rc — draining ray leftovers and retrying"
    "$ENV_PY" -m ray.scripts.scripts stop --force >/dev/null 2>&1 || true
    pkill -u "$USER" -f "$RAY_TMPDIR" 2>/dev/null || true
    sleep 10
    rm -rf "$RAY_TMPDIR" || true
  done
  if [ "$domain_ok" -ne 1 ]; then
    echo "!!! $domain FAILED (see $dlog)"
    failed_domains="$failed_domains $domain"
  fi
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
