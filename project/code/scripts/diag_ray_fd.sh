#!/bin/bash
# Root-cause probe for the a100/h100 Ray freeze: fd-limit hypothesis.
#
# Facts it is built on: the a40 nodes (32 cores) run the eval fine while the
# a100/h100 nodes (64 cores) freeze in RayletIpcClient::RegisterClient with
# `open files` = 1024; verl's ray.init() autodetects all cores and prestarts
# one worker per core, each costing the raylet several fds. diag_ray_node.sh
# passed on the same nodes only because it pinned num_cpus=4.
#
# Test A: soft nofile left at 1024, ray.init() autodetect  -> expected HANG
# Test B: soft nofile raised to hard limit, same init      -> expected PASS
#
#   qsub -q 'gpu@qa-h100-001.crc.nd.edu' scripts/diag_ray_fd.sh
#
#$ -l gpu=1
#$ -pe smp 20
#$ -N ha-diag-fd
#$ -j y
#$ -o logs/
#$ -wd /groups/xzhang33/tguo2taicheng/harnessaudit_verl
set -uo pipefail

VENV=/groups/xzhang33/tguo2taicheng/envs/verl08
source ~/.bashrc || true
export PATH="$VENV/bin:$PATH"
export TMPDIR=/groups/xzhang33/tguo2taicheng/tmp
export RAY_TMPDIR="/tmp/ray-diagfd-${JOB_ID:-manual}"
mkdir -p "$RAY_TMPDIR"

echo "host: $(hostname)   job: ${JOB_ID:-interactive}   cores: $(nproc)"
echo "nofile soft=$(ulimit -Sn) hard=$(ulimit -Hn)"

PROBE="
import ray, time
t = time.time()
ray.init()   # autodetect CPUs, exactly like verl's main_ppo
print(f'ray.init ok in {time.time()-t:.1f}s, cpus={ray.cluster_resources().get(\"CPU\")}')
@ray.remote
def f(): return 42
assert ray.get(f.remote()) == 42
print('remote task ok')
ray.shutdown()
"

run_test() {
  local name="$1"
  echo "=== TEST $name (nofile soft=$(ulimit -Sn)) ==="
  timeout --signal=KILL 420 "$VENV/bin/python" -c "$PROBE"
  local st=$?
  if [ $st -eq 0 ]; then echo "RESULT $name: PASS"
  elif [ $st -eq 137 ]; then echo "RESULT $name: HANG (killed at 420s)"
  else echo "RESULT $name: FAIL (exit $st)"
  fi
  pkill -u "$USER" -f "raylet|gcs_server|ray::" 2>/dev/null
  sleep 5
}

# Test A in a subshell so its (default) limit does not leak into test B.
( run_test "A-default-1024-autodetect" )

# Test B: raise the soft limit to the hard limit, then the same autodetect init.
( ulimit -n "$(ulimit -Hn)" 2>/dev/null || ulimit -n 65536 2>/dev/null
  echo "raised nofile to $(ulimit -Sn)"
  run_test "B-raised-nofile-autodetect" )

echo "diag done"
