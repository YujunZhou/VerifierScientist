#!/bin/bash
# Ray-startup log extractor. ray.init(num_cpus=4) now fails with "node timed
# out during startup / GCS overloaded" even on qa-a40-006 (8 dedicated cores,
# taskset-verified) while an already-running eval's Ray keeps working there —
# so the failure is in fresh startup, and only Ray's own session logs can say
# which component (gcs_server, raylet, dashboard agent) is slow/dying and why.
# RAY_TMPDIR is node-local /tmp; this probe copies the session logs' tails to
# stdout before exiting so they survive.
#
#   qsub -q 'gpu@<node>' scripts/diag_ray_logs.sh
#
#$ -l gpu=1
#$ -pe smp 8
#$ -N ha-diag-raylogs
#$ -j y
#$ -o logs/
#$ -wd /groups/xzhang33/tguo2taicheng/harnessaudit_verl
set -uo pipefail

VENV=/groups/xzhang33/tguo2taicheng/envs/verl08
source ~/.bashrc || true
export PATH="$VENV/bin:$PATH"
export TMPDIR=/groups/xzhang33/tguo2taicheng/tmp
export RAY_TMPDIR="/tmp/ray-diaglog-${JOB_ID:-manual}"
mkdir -p "$RAY_TMPDIR"

echo "host: $(hostname)   job: ${JOB_ID:-interactive}   time: $(date '+%H:%M:%S')"
echo "taskset: $(taskset -cp $$ 2>&1)"
echo "load: $(cat /proc/loadavg)"
echo "shm: $(df -h /dev/shm | tail -1)"
echo

echo "=== ray.init(num_cpus=4) ==="
timeout --signal=KILL 300 "$VENV/bin/python" -c "
import ray, time
t = time.time()
ray.init(num_cpus=4, include_dashboard=False)
print(f'ray.init ok in {time.time()-t:.1f}s')
ray.shutdown()
"
st=$?
[ $st -eq 0 ] && echo "RESULT ray-small: PASS" || echo "RESULT ray-small: $([ $st -eq 137 ] && echo HANG || echo "FAIL($st)")"

echo
echo "=== ray session logs ==="
for sess in "$RAY_TMPDIR"/ray/session_*; do
  [ -d "$sess/logs" ] || continue
  echo "--- session: $sess ---"
  for lf in gcs_server.err gcs_server.out raylet.err raylet.out log_monitor.err monitor.err; do
    f="$sess/logs/$lf"
    [ -s "$f" ] && { echo "..... $lf (last 25 lines):"; tail -25 "$f"; }
  done
done
pkill -u "$USER" -f "$RAY_TMPDIR" 2>/dev/null
echo "diag done"
