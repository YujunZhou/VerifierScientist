import unittest
import tempfile
from pathlib import Path
from vs.dispatch import Queue, Paused
from vs.runtime import isolated_job


class SingleStage(unittest.TestCase):
    def test_fresh_worker_and_pause(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            q = Queue(root)
            cfg = {"scope": "demo"}
            do = isolated_job(q, cfg)
            q.add("start", dict(kind="preflight"))
            q.run(do)
            self.assertTrue(q.result("start")["passed"])
            q.pause()
            with self.assertRaises(Paused):
                do("probe", dict(kind="probe", domain="finance", n=8), root)

    def test_compare_rejects_missing_seed_or_repeat(self):
        from vs.comparison import validate_panel
        from vs.plan import SEEDS

        rows = {str(s): {"t": [dict(Y=1)] * 24} for s in SEEDS}
        validate_panel(rows, {"t": True}, 24)
        with self.assertRaises(ValueError):
            validate_panel(rows, {"t": True}, 32)
        with self.assertRaises(ValueError):
            validate_panel(rows, {"t": False}, 24)
        rows.pop(str(SEEDS[-1]))
        with self.assertRaises(ValueError):
            validate_panel(rows, {"t": True}, 24)
