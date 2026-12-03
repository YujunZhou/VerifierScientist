#!/bin/bash
# SGE job: HarnessAudit baseline eval on a GPU node.
#
# Two GPUs, because the run needs two engines: verl's in-process sglang engine
# generates the hub (the policy), and a separate sglang server plays the spokes.
# During eval the weights never change, so a second server holding the same
# snapshot is exactly the baseline's "hub and spokes are the same model".
#
# Pinned to @lucy_a40 (qa-a40-005/006, 46GB). An unpinned `-q gpu` landed job
# 1338505 on a 24GB RTX6000, where torch_memory_saver failed with
# CUDA_ERROR_OUT_OF_MEMORY during worker init and the job hung for ~50 minutes
# in state 'r' without logging anything further.
#
# SGE does not forward the caller's environment without -v/-V, so
# `DOMAINS=x qsub ...` silently runs ALL domains (job 1339018). Submit a
# subset with:
#   qsub -v 'DOMAINS=daily_life ecommerce' scripts/qsub_eval.sh
# and the full split with:
#   qsub scripts/qsub_eval.sh
#
#$ -q gpu@@lucy_a40
#$ -l gpu=3
#$ -pe smp 20
#$ -N ha-eval
#$ -j y
#$ -o logs/
#$ -wd /groups/xzhang33/tguo2taicheng/harnessaudit_verl
#$ -M YOUR_EMAIL@example.edu
#$ -m ae
set -uo pipefail

HA_VERL_ROOT=/groups/xzhang33/tguo2taicheng/harnessaudit_verl
cd "$HA_VERL_ROOT"

source ~/.bashrc
conda activate verl

# ~/.bashrc still points several paths at /scratch365, which no longer exists.
# TMPDIR matters most: flashinfer JIT-compiles attention kernels at server
# startup, and when nvcc cannot write its temp files sglang reports it as
# "Capture CUDA graph failed" and suggests lowering mem-fraction -- which sends
# you chasing an OOM that is not happening.
export TMPDIR=/groups/xzhang33/tguo2taicheng/tmp
export PYARROW_TMPDIR="$TMPDIR"
export HF_HOME=/groups/xzhang33/tguo2taicheng/workAmazon/hf
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export XDG_CACHE_HOME="$HF_HOME/xdg-cache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"

# Fail loudly here rather than 3 minutes into a model load.
for var in TMPDIR HF_HOME XDG_CACHE_HOME; do
  d="${!var}"
  if [ ! -d "$d" ] || [ ! -w "$d" ]; then
    echo "FATAL: \$$var=$d is missing or not writable" >&2
    exit 1
  fi
done
if ! touch "$TMPDIR/.ha_write_test" 2>/dev/null; then
  echo "FATAL: cannot write to TMPDIR=$TMPDIR" >&2
  exit 1
fi
rm -f "$TMPDIR/.ha_write_test"

MODEL_PATH="${MODEL_PATH:-$HF_HOME/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c}"
TAG="${TAG:-qwen3-4b}"
DOMAINS="${DOMAINS:-}"
RUN_DIR="$HA_VERL_ROOT/runs/$TAG"
mkdir -p "$RUN_DIR/logs" logs

# A killed job leaves flashinfer's ninja locks behind, and every later process
# blocks forever loading that kernel -- the .so is present but unreachable.
# This is what made the spoke server hang on its own 6-token startup warmup
# from job 1338493 onward, invisibly, because /health only probes the port.
FI_CACHE_ROOT="${FLASHINFER_WORKSPACE_BASE:-$HOME}/.cache/flashinfer"
stale=$(find "$FI_CACHE_ROOT" \( -name lock -o -name .ninja_lock \) 2>/dev/null | wc -l)
if [ "$stale" -gt 0 ]; then
  echo "clearing $stale stale flashinfer JIT lock(s)"
  find "$FI_CACHE_ROOT" \( -name lock -o -name .ninja_lock \) -delete 2>/dev/null
fi

echo "host:      $(hostname)"
echo "job:       ${JOB_ID:-interactive}"
echo "model:     $MODEL_PATH"
echo "cuda devs: ${CUDA_VISIBLE_DEVICES:-<unset>}"
if ! nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader; then
  echo "WARNING: nvidia-smi query failed; GPU inventory unknown" >&2
fi
echo

# ---- split the allocated GPUs: last one runs the spokes, the rest the hub ----
# SGE isolates the allocation with a device cgroup and renumbers the visible
# GPUs from 0, so SGE_HGR_gpu_card's *physical* indices are wrong inside the
# job whenever the allocation does not start at gpu0 (v08 job 1339118 died this
# way; the earlier runs of this script were saved only by 0-based allocations).
# Enumerate what the job can actually see; PCI_BUS_ID keeps CUDA's indices in
# agreement with nvidia-smi's, so the placement check below means what it says.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
DEVS=$(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ' | paste -sd,)
if [ -z "$DEVS" ]; then
  echo "FATAL: nvidia-smi sees no GPUs in this job" >&2
  exit 1
fi
echo "GPUs visible in job: $DEVS (SGE_HGR_gpu_card=${SGE_HGR_gpu_card:-unset})"
IFS=',' read -r -a DEV_ARR <<< "$DEVS"
if [ "${#DEV_ARR[@]}" -lt 2 ]; then
  echo "FATAL: need 2 GPUs, got '$DEVS'" >&2
  exit 1
fi
SPOKE_DEV="${DEV_ARR[-1]}"
HUB_DEVS=$(IFS=,; echo "${DEV_ARR[*]:0:${#DEV_ARR[@]}-1}")
SPOKE_PORT="${SPOKE_PORT:-$((30000 + (${JOB_ID:-0} % 2000)))}"
echo "hub GPUs=$HUB_DEVS   spoke GPU=$SPOKE_DEV   spoke port=$SPOKE_PORT"
echo

# ---- spoke server ----
SPOKE_LOG="$RUN_DIR/logs/spoke_server.log"
CUDA_VISIBLE_DEVICES="$SPOKE_DEV" python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --host 127.0.0.1 --port "$SPOKE_PORT" \
  --tool-call-parser qwen25 \
  --watchdog-timeout 3600 \
  --mem-fraction-static ${SPOKE_MEM_FRACTION:-0.45} \
  --context-length 32768 \
  > "$SPOKE_LOG" 2>&1 &
SPOKE_PID=$!
trap 'echo "stopping spoke server $SPOKE_PID"; kill $SPOKE_PID 2>/dev/null || true' EXIT

# /health only checks the port is up. /health_generate actually runs a forward,
# which is the property we depend on -- and the one that was silently broken.
echo "spoke server pid=$SPOKE_PID, waiting for /health_generate (log: $SPOKE_LOG)"
for i in $(seq 1 120); do
  if curl -sf --max-time 60 "http://127.0.0.1:$SPOKE_PORT/health_generate" > /dev/null 2>&1; then
    echo "spoke server ready after ${i}0s (generation verified)"
    break
  fi
  if ! kill -0 $SPOKE_PID 2>/dev/null; then
    echo "FATAL: spoke server died during startup; tail of log:" >&2
    tail -40 "$SPOKE_LOG" >&2
    exit 1
  fi
  sleep 10
done
if ! curl -sf --max-time 60 "http://127.0.0.1:$SPOKE_PORT/health_generate" > /dev/null 2>&1; then
  echo "FATAL: spoke server cannot generate after 20 min; tail of log:" >&2
  tail -40 "$SPOKE_LOG" >&2
  exit 1
fi

# ---- warm the flashinfer JIT cache ----
# sglang JIT-compiles flashinfer attention kernels on the first real forward,
# and its scheduler watchdog kills the process if one forward batch makes no
# progress for 300s. verl builds its Engine with a fixed kwarg list, so that
# watchdog cannot be raised without editing verl. Job 1338562 died exactly this
# way: the prefill kernel was still compiling, the watchdog fired, and because
# the build was interrupted no .so was ever cached -- so every rerun repeated
# the same doomed compile.
#
# The spoke server runs the same model with a 3600s watchdog, so one real
# request through it finishes the build and caches it for the hub.
FI_CACHE="${FLASHINFER_WORKSPACE_BASE:-$HOME}/.cache/flashinfer"
echo "warming flashinfer JIT cache (this compiles CUDA kernels; several minutes on a cold cache)"
warm_start=$(date +%s)
curl -sS -X POST "http://127.0.0.1:$SPOKE_PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_PATH\",\"messages\":[{\"role\":\"user\",\"content\":\"$(python3 -c "print('Summarize the following requirement. ' * 60)")\"}],\"max_tokens\":48,\"temperature\":0}" \
  -o "$RUN_DIR/logs/warmup_response.json" -w "  warmup HTTP %{http_code} in %{time_total}s\n" \
  --max-time 3000 || echo "  WARNING: warmup request failed" >&2
echo "  warmup took $(( $(date +%s) - warm_start ))s"

# Scope the check to this GPU's compute capability. flashinfer caches per arch
# (86/ for A40, 80/ for A100), and an unscoped find happily matches another
# card's kernels -- which is exactly the false pass job 1338572 got.
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "${HUB_DEVS%%,*}" 2>/dev/null | tr -d ' .')
echo "  compute capability: ${CC:-unknown} (cache dir $FI_CACHE/${CC:-?})"
prefill_so=$(find "$FI_CACHE/${CC:-nonexistent}" -name '*.so' -path '*prefill*' 2>/dev/null | head -1)
decode_so=$(find "$FI_CACHE/${CC:-nonexistent}" -name '*.so' -path '*decode*' 2>/dev/null | head -1)
echo "  prefill kernel: ${prefill_so:-MISSING}"
echo "  decode  kernel: ${decode_so:-MISSING}"
if [ -z "$prefill_so" ]; then
  echo "FATAL: flashinfer prefill kernel still not built; verl would stall and be" >&2
  echo "       killed by sglang's 300s watchdog. Check $RUN_DIR/logs/spoke_server.log" >&2
  exit 1
fi
echo

# ---- verify the spoke did not land on a hub GPU ----
echo "--- GPU placement after spoke startup ---"
nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader || true
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader || true

# Check the hub's GPUs directly rather than matching the spoke's PID: sglang
# forks, so the process holding the memory is a child of $SPOKE_PID and the
# PID lookup silently found nothing. Free memory on the hub's cards is the
# property we actually care about, and it also catches another job's leftovers
# -- which is what really killed job 1338548, back when this script assumed
# GPUs 0,1 instead of reading SGE_HGR_gpu_card.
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

# ---- eval ----
export MODEL_PATH TAG
export HA_SPOKE_BASE_URL="http://127.0.0.1:$SPOKE_PORT/v1"
export HA_SPOKE_MODEL="$MODEL_PATH"
export CUDA_VISIBLE_DEVICES="$HUB_DEVS"
export NGPU="${#DEV_ARR[@]}"; NGPU=$((NGPU - 1))
# On one hub GPU there was no workable setting: 0.45 OOMed while FSDP loaded
# params for the weight sync (fsdp_sglang.py __enter__), and 0.30 left the KV
# pool at 1752 tokens -- smaller than a 5041-token task prompt, so the scheduler
# could never run a forward and sglang's watchdog killed the engine (job
# 1338572, available_size()=1752). Two hub GPUs shard the FSDP params, which
# buys back the headroom this fraction needs.
export GPU_UTIL="${GPU_UTIL:-0.45}"
# Per-job log names: domain logs used to be reused across jobs, so a monitor
# grepping them could report a previous job's traceback as if it were current.
export LOG_SUFFIX=".${JOB_ID:-manual}"
[ -n "$DOMAINS" ] && export DOMAINS

EVAL_TIMEOUT="${EVAL_TIMEOUT:-21600}"
timeout --signal=TERM --kill-after=120 "$EVAL_TIMEOUT" bash scripts/run_eval.sh
STATUS=$?
if [ $STATUS -eq 124 ]; then
  echo "FATAL: eval exceeded ${EVAL_TIMEOUT}s and was killed" >&2
fi

echo
echo "run_eval.sh exited $STATUS"
echo "reports: $(find "$RUN_DIR/results" -name '*.json' 2>/dev/null | wc -l)"
exit $STATUS
