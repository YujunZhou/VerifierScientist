"""Run complete conditional plans and render the actual reports without loading weights."""

import io
import json
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import __main__ as cli
from . import design, fleet, native
from .test_design import make_row
from .test_science import CANARY, history


class Pipeline(unittest.TestCase):
    def test_all_stages(self):
        mock_science = history()

        def key(j):
            return json.dumps(j, sort_keys=True)

        lookup = {key(j): r for wave in mock_science for j, r in wave}
        calls = []

        def run(models, job):
            calls.append(key(job))
            if "task" in job:
                return make_row(job, ready=int(job["stage"] != "pilot"))
            return lookup[key(job)]

        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "g09-offline"
            fleet.start(root, 5, "fake")
            text = io.StringIO()
            with (
                patch.object(design, "run", run),
                patch.object(native, "prepare", return_value="fake"),
                redirect_stdout(text),
                ThreadPoolExecutor(5) as pool,
            ):
                list(
                    pool.map(
                        lambda n: cli.dispatch(root, n, lambda k: nullcontext(), 0.002),
                        range(5),
                    )
                )
                cli.dispatch(root, 0, lambda _: self.fail("reopened a sealed run"))
            info = fleet.status(root)
            self.assertEqual(
                (info["phase"], info["sealed"], info["faults"]), ("done", 9, 0)
            )
            self.assertEqual(len(calls), 256 + len(lookup))
            self.assertEqual(set(Counter(calls).values()), {1})
            for i, file in enumerate(sorted(root.glob("G09_REPORT_*.txt")), 1):
                result = file.read_text()
                self.assertTrue(fleet.check_report(result))
                self.assertNotIn(CANARY, result)
                self.assertIn("state=final" if i == 9 else "state=partial", result)
            report = fleet.read_report(root)
            self.assertIn(report, text.getvalue())
            self.assertIn("SCI 6/6", report)
            self.assertIn("ROUTE request reask", report)
            self.assertLess(len(report.encode()), 30000)

    def test_bad_or_sibling_paths(self):
        with TemporaryDirectory() as tmp:
            store = Path(tmp)
            for raw in (
                "g09-relative",
                str(store / "g08-before"),
                str(store / "g09-tiny"),
                str(store / "models" / "g09-abcdef"),
            ):
                with (
                    patch.dict("os.environ", MODELS=str(store / "models"), G09_OUT=raw),
                    self.assertRaises(ValueError),
                ):
                    cli.folder()
