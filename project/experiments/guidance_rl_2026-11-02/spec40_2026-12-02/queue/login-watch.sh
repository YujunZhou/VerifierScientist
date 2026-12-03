#!/bin/bash
set -eu
cd /groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02/spec40_2026-12-02/queue
exec /usr/bin/python3 -Bu series.py --submit-host >> submit-host.log 2>&1
