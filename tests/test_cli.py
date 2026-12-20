import tempfile, unittest
from pathlib import Path
from vs.cli import main, load_run


class Entry(unittest.TestCase):
    def test_no_reuse(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "new"
            main(["demo", "--root", str(root), "--once"])
            self.assertEqual(load_run(root)["scope"], "demo")
            self.assertIn("模拟自检", (root / "outbox/INDEX.md").read_text())
            self.assertRaises(
                FileExistsError, main, ["demo", "--root", str(root), "--once"]
            )

    def test_invalid_init(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "new"
            self.assertRaises(
                ValueError,
                main,
                [
                    "init",
                    "--root",
                    str(root),
                    "--data",
                    str(td),
                    "--model",
                    str(td),
                    "--max-workers",
                    "1",
                    "--gpu-hours",
                    "1",
                ],
            )
            self.assertFalse(root.exists())
