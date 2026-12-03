#!/bin/bash
# Cpuset probe: how many CPU cores does an SGE job's cgroup actually get on
# this node? Fallout of diag_ray_fd on qa-a100-002: `-pe smp 20` yielded a
# 1-core cpuset (nproc=1) and ray.init() died of GCS/raylet registration
# timeouts — while identical evals run fine on the qa-a40 nodes. Raising
# nofile changed nothing, so fd limits are exonerated; CPU starvation is the
# suspect. This prints the allocation and times a small ray.init as a
# liveness check.
#
#   qsub -q 'gpu@<node>' scripts/diag_cpuset.sh                 # default binding
#   qsub -q 'gpu@<node>' -binding linear:20 scripts/diag_cpuset.sh  # explicit
#
#$ -l gpu=1
#$ -pe smp 20
#$ -N ha-diag-cpuset
#$ -j y
#$ -o logs/
#$ -wd /groups/xzhang33/tguo2taicheng/harnessaudit_verl
set -uo pipefail

VENV=/groups/xzhang33/tguo2taicheng/envs/verl08
source ~/.bashrc || true
export PATH="$VENV/bin:$PATH"
export TMPDIR=/groups/xzhang33/tguo2taicheng/tmp
export RAY_TMPDIR="/tmp/ray-diagcs-${JOB_ID:-manual}"
mkdir -p "$RAY_TMPDIR"

echo "host: $(hostname)   job: ${JOB_ID:-interactive}"
echo "nproc: $(nproc)   (node total: $(getconf _NPROCESSORS_ONLN 2>/dev/null || grep -c ^processor /proc/cpuinfo))"
echo "taskset: $(taskset -cp $$ 2>&1)"
for f in /sys/fs/cgroup/cpuset.cpus.effective /sys/fs/cgroup/AGE/*/cpuset.cpus /proc/self/cpuset; do
  [ -r "$f" ] && echo "$f: $(cat "$f" 2>/dev/null | head -1)"
done
cg=$(cat /proc/self/cgroup 2>/dev/null | head -3)
echo "cgroup: $cg"
echo "SGE_BINDING=${SGE_BINDING:-unset}"
echo

echo "=== ray.init(num_cpus=4) liveness/timing ==="
timeout --signal=KILL 300 "$VENV/bin/python" -c "
import ray, time
t = time.time()
ray.init(num_cpus=4, include_dashboard=False)
print(f'ray.init ok in {time.time()-t:.1f}s')
ray.shutdown()
"
st=$?
[ $st -eq 0 ] && echo "RESULT ray-small: PASS" || echo "RESULT ray-small: $([ $st -eq 137 ] && echo HANG || echo "FAIL($st)")"
# Kill ONLY this probe's ray session (matched via RAY_TMPDIR in the cmdline) —
# a bare `pkill raylet` would murder any co-resident eval job's Ray (the 2B-50k
# main run shares qa-a40-006 with the control probe).
pkill -u "$USER" -f "$RAY_TMPDIR" 2>/dev/null
echo "diag done"
