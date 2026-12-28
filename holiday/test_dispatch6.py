"""CPU-only smoke of the four ledgers. Synthetic models and data, real claims/sealing."""

import json
import os
import tempfile
import threading
import unittest
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_run04 as old

import dispatch6 as d
import schedule6 as s
import study6 as six

w = d.w


def block(v, meters, rows, job):
    _, alias, _, _ = job
    assert not rows if alias[0] == "S" else rows[alias].split == alias[0] and alias[0] in "PT"
    meters["4"].counts.update(requests=1, generated_tokens=2, prompt_tokens=6)
    return {"success": 1}


def valid(x, job):
    if x != {"success": 1}:
        raise ValueError("private text")


def summary(ds):
    return {"count": len(ds)}


def settings(n):
    return SimpleNamespace(
        execute=block,
        validate=valid,
        signal=lambda _: True,
        brief=summary,
        summary=summary,
    )


@contextmanager
def rig(parent, n=4):
    models = parent / "models"
    models.mkdir()
    out = parent / ("g06-" + "a" * 24)
    with ExitStack() as stack:
        for cm in (
            patch.dict(
                os.environ,
                G06_OUT=str(out),
                G06_ID="a" * 24,
                G06_NODES=str(n),
                G06_HOURS="10",
                MODELS=str(models),
                CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
            ),
            patch.object(w, "host", lambda: str(threading.get_ident())),
            patch.object(w.run, "versions", return_value={"sim": "ok"}),
            patch.object(d, "project_subset"),
            patch.object(w.run.pp, "quiet", nullcontext),
            patch.object(w.run.guided.dm, "verify", return_value=old.fake_plan({}, 2)["models"]),
            patch.object(
                w.run.guided,
                "engines",
                lambda *a: nullcontext({i: old.Stub(i) for i in "49"}),
            ),
            patch.object(w.flow43, "config", lambda *a: nullcontext()),
            patch.object(d.dispatch_n, "sandbox_probe"),
            patch.object(d, "Study", lambda t, n, h: six.Study(t, n, h, settings(t))),
            patch.dict(s.CAP, dict(native=3, forecast=3, control=3, groups=1)),
        ):
            stack.enter_context(cm)
        yield out


class Design(unittest.TestCase):
    def test_sizes(self):
        slots = s.layout(25)
        self.assertEqual([slots.count((t, 0, n)) for t, n in zip(s.ORDER, (10, 10, 4, 1))], [1] * 4)
        self.assertEqual(len(set(slots)), 25)
        self.assertEqual(
            [len(six.Study(t, n, 10).inventory("screen")[3]) for t, n in zip(s.ORDER, (10, 10, 4, 1))],
            [128, 128, 32, 192],
        )
        for n in (2, 26, True, -1):
            with self.assertRaises(ValueError):
                s.layout(n)
        study = six.Study("forecast", 10, 10)
        _, _, rows, jobs = study.inventory("transfer18")
        self.assertEqual(set(rows), {f"PD0{i}" for i in range(1, 5)})
        self.assertEqual(len(jobs), 144)
        self.assertFalse(six.Study("control", 5, 10).inventory("screen")[2])

    def test_numeric(self):
        for bad in [
            dict(x=None),
            dict(x="text"),
            {1: 2},
            {"a;b": 3},
            dict(x=float("nan")),
            dict(x=True),
        ]:
            with self.assertRaises(ValueError):
                six.numeric(bad, 6)

    def test_routes(self):
        obs = dict(
            families=2,
            strong_families=0,
            track="native",
            nodes=10,
            duration=6100,
            setup=400,
            work=128,
            elapsed=6100,
        )
        hist = {"screen": obs}
        nxt, _ = s.route("native", hist, 36000)
        self.assertTrue(nxt.startswith("fresh"))
        self.assertEqual(s.route("native", {**hist, nxt: obs}, 36000)[1], "no_repeated_contrast")
        self.assertEqual(s.route("native", hist, 6500)[1], "short_window")
        self.assertEqual(s.route("native", hist, 5900)[1], "window")
        obs.update(families=1)
        self.assertEqual(s.route("native", hist, 36000)[1], "insufficient_coverage")

    def test_cli_roundtrip(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            rig(Path(folder)) as output,
            redirect_stdout(StringIO()) as stream,
        ):
            self.assertEqual(d.main(["init"]), 0)
            with self.assertRaises(ValueError):
                d.main(["init"])
            with self.assertRaises(ValueError):
                d.main(["launch", "4"])
            with patch.dict(os.environ, G06_NODES="12"):
                with self.assertRaises(ValueError):
                    d.main(["launch", "0"])
            for slot in range(4):
                self.assertEqual(d.main(["launch", str(slot)]), 0)
            with redirect_stdout(StringIO()) as brief:
                self.assertEqual(d.main(["finish"]), 0)
            self.assertEqual(brief.getvalue().count("G06_END"), 16)
            self.assertNotIn("DETAIL", brief.getvalue())
            self.assertEqual(d.main(["detail"]), 0)
            self.assertNotIn(str(output), stream.getvalue())
            # An invalid block can invalidate only its own track.
            bad = next((output / "native" / "screen" / "blocks").glob("*.json"))
            bad.write_text(json.dumps({}))
            with redirect_stdout(StringIO()) as rest:
                self.assertEqual(d.main(["finish"]), 1)
            self.assertEqual(rest.getvalue().count("G06_CLOSED"), 3)

    def test_safe_failure_and_early_release(self):
        msg = "SGLang 端口 33888 提前退出，退出码 -9"
        note = d.safe_error(RuntimeError(msg))
        self.assertNotIn("33888", note)
        self.assertIn("backend_exit=-9", note)
        self.assertNotIn("backend_exit", d.safe_error(RuntimeError(msg + " private")))
        with (
            tempfile.TemporaryDirectory() as folder,
            rig(Path(folder), 6) as output,
            redirect_stdout(StringIO()),
        ):
            d.main(["init"])
            with patch.object(w, "begin", side_effect=RuntimeError("stop")), self.assertRaises(RuntimeError):
                d.main(["launch", "0"])
            self.assertTrue((output / "native.START_FAILED").exists())
            with patch.object(d.time, "sleep", side_effect=AssertionError), self.assertRaises(ValueError):
                d.main(["launch", "4"])

    def test_interrupted(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            rig(Path(folder)),
            redirect_stdout(StringIO()) as stream,
        ):
            d.main(["init"])

            def stop(v, m, r, job):
                if job[3] == "fresh":
                    raise ValueError("sensitive")
                return block(v, m, r, job)

            with (
                patch.object(six.Study, "execute", staticmethod(stop)),
                self.assertRaises(ValueError),
            ):
                d.main(["launch", "0"])
            self.assertEqual(d.main(["finish"]), 1)
            self.assertEqual(d.main(["status"]), 1)
            self.assertIn("G06_PARTIAL native", stream.getvalue())
            self.assertNotIn("sensitive", stream.getvalue())


if __name__ == "__main__":
    unittest.main()
