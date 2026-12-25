"""Exercise the shell control flow with local stubs only, without a scheduler or GPU."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class Launcher(unittest.TestCase):
    def test_slurm_pause_does_not_collect_or_claim_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Shell functions keep this offline even with a non-executable TMPDIR.
            stub = """
                srun() { touch "$OUT/PAUSE"; }
                python() { echo 'unexpected python invocation' >&2; return 91; }
                source "$0" slurm
            """
            env = dict(os.environ, OUT=tmp, NODES='12', SLURM_JOB_ID='fake',
                       SLURM_JOB_NUM_NODES='12')
            script = Path(__file__).with_name("g02.sh").resolve()
            result = subprocess.run(["bash", "-c", stub, str(script)], cwd=tmp,
                                    env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("PAUSED", result.stdout)
            self.assertFalse((root / "return.zip").exists())
