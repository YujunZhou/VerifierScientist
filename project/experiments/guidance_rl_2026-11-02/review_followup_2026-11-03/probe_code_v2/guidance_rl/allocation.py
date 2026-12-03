"""Keep the user's existing allocation alive while bounded commands are repaired."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from .core import atomic_json
from .pipeline import require_approval


def run(c, approval):
    require_approval(c, approval)
    root = Path(c['experiment_dir']) / 'gpu_control'
    for name in ('tasks', 'results', 'logs'):
        (root / name).mkdir(parents=True, exist_ok=True)
    atomic_json(root / 'allocation.json', {'job_id': os.getenv('JOB_ID'),
        'host': os.uname().nodename, 'cuda_visible_devices': os.getenv('CUDA_VISIBLE_DEVICES'),
        'sge_gpu': os.getenv('SGE_HGR_gpu'), 'started': time.time(),
        'policy': 'Retain allocation on task failure; release only on explicit request or scheduler termination'})
    while True:
        for path in sorted((root / 'tasks').glob('*.json')):
            output = root / 'results' / path.name
            if output.exists():
                continue
            task = json.loads(path.read_text())
            argv = task['argv']
            if not isinstance(argv, list) or not argv or not all(isinstance(a, str) for a in argv):
                raise ValueError('Expected explicit command argv')
            env = dict(os.environ, **task.get('env', {}))
            started = time.time()
            atomic_json(root / 'active.json', {'task': path.name, 'started': started})
            proc = None
            try:
                with (root / 'logs' / (path.stem + '.log')).open('a') as log:
                    proc = subprocess.Popen(argv, cwd=task.get('cwd', c['code_root']),
                        env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    rc = proc.wait(timeout=task.get('timeout_seconds', 3600))
                result = {'returncode': rc, 'started': started, 'finished': time.time()}
            except Exception as error:
                if proc is not None and proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try: proc.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL); proc.wait()
                result = {'error': f'{type(error).__name__}: {error}', 'started': started, 'finished': time.time()}
            atomic_json(output, result)
            atomic_json(root / 'active.json', {'task': None, 'last_finished': path.name})
        time.sleep(5)
