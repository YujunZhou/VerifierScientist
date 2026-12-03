#!/bin/bash
# SGE job: GRPO training on Train-R (verl >= 0.8 stack, Qwen3.5-capable).
#
# Clone of qsub_eval_v08.sh's environment + spoke bring-up, but the payload is
# run_train_v08.sh: ONE main_ppo training run over the merged train_r_v08
# parquet instead of the per-domain eval loop. GPU split is the same shape:
# last visible GPU serves the spokes, the rest are the hub (FSDP actor +
# in-process sglang engine). Default request is 2 GPUs (1 hub + 1 spoke) per
# the 08-11 plan: A100-80GB hub + CPU-offloaded optimizer fits a 4B; escalate
# to gpu=4 only if that OOMs.
#
#   qsub -q 'gpu@qa-a100-003.crc.nd.edu' scripts/qsub_train_v08.sh
#
#$ -q gpu@@lucy
#$ -l gpu=2
#$ -pe smp 12
#$ -N ha-train-v08
#$ -j y
#$ -o logs/
#$ -wd /groups/xzhang33/tguo2taicheng/harnessaudit_verl
#$ -M YOUR_EMAIL@example.edu
#$ -m ae
set -uo pipefail

HA_VERL_ROOT=/groups/xzhang33/tguo2taicheng/harnessaudit_verl
VENV=/groups/xzhang33/tguo2taicheng/envs/verl08
cd "$HA_VERL_ROOT"

source ~/.bashrc || true
export PATH="$VENV/bin:$PATH"

# See qsub_eval_v08.sh for the archaeology behind every export below; this
# file keeps them byte-compatible rather than re-deriving them.
export LD_LIBRARY_PATH="$VENV/lib/python3.11/site-packages/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TRITON_CACHE_DIR=/groups/xzhang33/tguo2taicheng/tmp/triton-cache
mkdir -p "$TRITON_CACHE_DIR"
export TMPDIR=/groups/xzhang33/tguo2taicheng/tmp
export RAY_TMPDIR="/tmp/ray-${JOB_ID:-manual}"
mkdir -p "$RAY_TMPDIR"
export PYARROW_TMPDIR="$TMPDIR"
export HF_HOME=/groups/xzhang33/tguo2taicheng/workAmazon/hf
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export XDG_CACHE_HOME="$HF_HOME/xdg-cache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"

for var in TMPDIR HF_HOME XDG_CACHE_HOME; do
  d="${!var}"
  if [ ! -d "$d" ] || [ ! -w "$d" ]; then
    echo "FATAL: \$$var=$d is missing or not writable" >&2
    exit 1
  fi
done

MODEL_PATH="${MODEL_PATH:-$(ls -d "$HF_HOME"/hub/models--Qwen--Qwen3.5-4B/snapshots/*/ | head -1)}"
MODEL_PATH="${MODEL_PATH%/}"
TAG="${TAG:-qwen3.5-4b-trainR}"
RUN_DIR="$HA_VERL_ROOT/runs/$TAG"
mkdir -p "$RUN_DIR/logs" logs

export FLASHINFER_WORKSPACE_BASE=/groups/xzhang33/tguo2taicheng/tmp/flashinfer-ws
mkdir -p "$FLASHINFER_WORKSPACE_BASE"

export RAY_agent_register_timeout_ms=600000
export RAY_enable_metrics_collection=false
echo "prewarming ray agent imports (NFS -> page cache)"
time "$VENV/bin/python" -c "import ray, ray.dashboard.agent" 2>/dev/null || true

if [ "${KILL_STRAY_GPU_PROCS:-0}" = "1" ]; then
  for pid in $(pgrep -u "$USER" -f "sglang|verl.trainer.main_ppo|ray::" 2>/dev/null); do
    [ "$pid" = "$$" ] && continue
    echo "killing stray process $pid: $(ps -o args= -p "$pid" 2>/dev/null | cut -c1-100)"
    kill -KILL "$pid" 2>/dev/null || true
  done
  sleep 5
fi

FI_CACHE_ROOT="${FLASHINFER_WORKSPACE_BASE:-$HOME}/.cache/flashinfer"
stale=$(find "$FI_CACHE_ROOT" \( -name lock -o -name .ninja_lock \) 2>/dev/null | wc -l)
if [ "$stale" -gt 0 ]; then
  echo "clearing $stale stale flashinfer JIT lock(s)"
  find "$FI_CACHE_ROOT" \( -name lock -o -name .ninja_lock \) -delete 2>/dev/null
fi

echo "host:      $(hostname)"
echo "job:       ${JOB_ID:-interactive}"
echo "python:    $VENV/bin/python ($($VENV/bin/python -V 2>&1))"
echo "model:     $MODEL_PATH"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || true
echo

# ---- split the allocated GPUs: last one runs the spokes, the rest the hub ----
export CUDA_DEVICE_ORDER=PCI_BUS_ID
DEVS=$(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ' | paste -sd,)
if [ -z "$DEVS" ]; then
  echo "FATAL: nvidia-smi sees no GPUs in this job" >&2
  exit 1
fi
echo "GPUs visible in job: $DEVS (SGE_HGR_gpu_card=${SGE_HGR_gpu_card:-unset})"
IFS=',' read -r -a DEV_ARR <<< "$DEVS"
if [ "${#DEV_ARR[@]}" -lt 2 ]; then
  echo "FATAL: need at least 2 GPUs, got '$DEVS'" >&2
  exit 1
fi
SPOKE_DEV="${DEV_ARR[-1]}"
HUB_DEVS=$(IFS=,; echo "${DEV_ARR[*]:0:${#DEV_ARR[@]}-1}")
NGPU=$(( ${#DEV_ARR[@]} - 1 ))
SPOKE_PORT="${SPOKE_PORT:-$((30000 + (${JOB_ID:-0} % 2000)))}"
echo "hub GPUs=$HUB_DEVS (NGPU=$NGPU)   spoke GPU=$SPOKE_DEV   spoke port=$SPOKE_PORT"
echo

# ---- spoke server (sglang 0.5.12, Qwen3.5 parsers) ----
export PYTHONFAULTHANDLER=1
SPOKE_LOG="$RUN_DIR/logs/spoke_server.log"
CUDA_VISIBLE_DEVICES="$SPOKE_DEV" "$VENV/bin/python" -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --host 127.0.0.1 --port "$SPOKE_PORT" \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --watchdog-timeout 3600 \
  --mem-fraction-static ${SPOKE_MEM_FRACTION:-0.45} \
  --context-length "${CONTEXT_LEN:-32768}" \
  ${SPOKE_EXTRA_FLAGS:---disable-cuda-graph} \
  > "$SPOKE_LOG" 2>&1 &
SPOKE_PID=$!
trap 'echo "stopping spoke server $SPOKE_PID"; kill $SPOKE_PID 2>/dev/null || true' EXIT

echo "spoke server pid=$SPOKE_PID, waiting for /health_generate (log: $SPOKE_LOG)"
for i in $(seq 1 "${SPOKE_WAIT_ITERS:-240}"); do
  if curl -sf --max-time 60 "http://127.0.0.1:$SPOKE_PORT/health_generate" > /dev/null 2>&1; then
    echo "spoke server ready after ${i}0s (generation verified)"
    break
  fi
  if ! kill -0 $SPOKE_PID 2>/dev/null; then
    echo "FATAL: spoke server died during startup; tail of log:" >&2
    tail -40 "$SPOKE_LOG" >&2
    exit 1
  fi
  if [ $(( i % 45 )) -eq 0 ]; then
    echo "--- still waiting after $(( i * 10 ))s; spoke GPU state:"
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader -i "$SPOKE_DEV" || true
  fi
  sleep 10
done
if ! curl -sf --max-time 60 "http://127.0.0.1:$SPOKE_PORT/health_generate" > /dev/null 2>&1; then
  echo "FATAL: spoke server cannot generate after $(( ${SPOKE_WAIT_ITERS:-240} / 6 )) min; tail of log:" >&2
  tail -40 "$SPOKE_LOG" >&2
  exit 1
fi

echo "warming kernel caches via spoke (compiles on a cold cache; may take minutes)"
warm_start=$(date +%s)
curl -sS -X POST "http://127.0.0.1:$SPOKE_PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_PATH\",\"messages\":[{\"role\":\"user\",\"content\":\"$("$VENV/bin/python" -c "print('Summarize the following requirement. ' * 60)")\"}],\"max_tokens\":48,\"temperature\":0}" \
  -o "$RUN_DIR/logs/warmup_response.json" -w "  warmup HTTP %{http_code} in %{time_total}s\n" \
  --max-time 3000 || echo "  WARNING: warmup request failed" >&2
echo "  warmup took $(( $(date +%s) - warm_start ))s"
echo

placement_ok=1
for d in $(echo "$HUB_DEVS" | tr ',' ' '); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$d" 2>/dev/null | tr -d ' ')
  echo "hub GPU $d: ${used:-?} MiB already in use"
  if [ -n "$used" ] && [ "$used" -gt "${HUB_GPU_MAX_PREUSED_MIB:-1024}" ]; then
    echo "FATAL: hub GPU $d already holds ${used} MiB before the hub starts" >&2
    placement_ok=0
  fi
done
[ "$placement_ok" -eq 1 ] || exit 1
echo

# ---- train ----
export MODEL_PATH TAG NGPU
export HA_MODEL_NAME="${HA_MODEL_NAME:-Qwen/Qwen3.5-4B}"
export HA_SPOKE_BASE_URL="http://127.0.0.1:$SPOKE_PORT/v1"

STATUS=0
timeout --signal=TERM --kill-after=120 "${TRAIN_TIMEOUT:-86400}" bash scripts/run_train_v08.sh || STATUS=$?
echo "run_train_v08.sh exited $STATUS"
exit $STATUS
