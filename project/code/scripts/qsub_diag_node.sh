#!/bin/bash
# Frozen job 1339396, take 3: TaskRunner never got created — the main_ppo
# driver is stuck between ray.init and the actor call. SIGABRT it; its
# faulthandler stack lands in the domain log via tee.
#$ -q gpu@qa-a40-006.crc.nd.edu
#$ -N ha-diag3
#$ -j y
#$ -o logs/
#$ -wd /groups/xzhang33/tguo2taicheng/harnessaudit_verl
set -uo pipefail

echo "host: $(hostname)   time: $(date)"
DRV=$(ps -u "$USER" -o pid,args | grep "verl.trainer.main_ppo" | grep -v grep | awk '{print $1}' | head -1)
echo "driver pid: ${DRV:-not found}"
[ -z "${DRV:-}" ] && exit 0
echo "--- driver thread states"
ps -L -p "$DRV" -o lwp,pcpu,state,wchan:35 | head -20
echo "--- SIGABRT driver"
kill -ABRT "$DRV"
sleep 10
echo "--- domain log tail after abort:"
tail -70 /groups/xzhang33/tguo2taicheng/harnessaudit_verl/runs/qwen3.5-4b/logs/daily_life.1339396.log
