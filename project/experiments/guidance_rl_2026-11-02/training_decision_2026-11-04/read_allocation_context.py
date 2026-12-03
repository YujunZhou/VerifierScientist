"""Read-only connection probe: no model, GPU context, API or training."""
import json,os,socket
from pathlib import Path
print(json.dumps({'host':socket.gethostname(),'uid':os.getuid(),'environment':{k:os.getenv(k) for k in ('JOB_ID','SGE_TASK_ID','SGE_PE_TASK_ID','CUDA_VISIBLE_DEVICES','SGE_HGR_gpu','SGE_HGR_gpu_card','PE_HOSTFILE')},'cgroup':Path('/proc/self/cgroup').read_text()},indent=2))
