"""End-to-end CPU tests. No model files, task payloads, labels or scheduler calls."""

import contextlib
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import zipfile

import runner as run
import results
import schedule as sched
import test_episodes as fake
from role_pair import run_pair


def plan(rows):
    return dict(
        batch="synthetic",
        format=results.FORMAT,
        structure=sched.describe(rows),
        versions={},
        nodes=12,
        models={k: dict(sha256=k * 64, revision=k * 40, tokenizer="a" * 64) for k in sched.SIZES},
        model_root="/unused",
        seed=11,
        base_head=run.src.BASE_HEAD,
        head="a" * 40,
        pack="b" * 64,
        g02_pack="c" * 64,
        source_sha256="d" * 64,
    )


def synthetic_pair(v, meters, row, i, prompt, router, expand=True):
    def policy(size):
        def answer(k, data):
            if k == "worker":
                if expand and router == "4" and i % 2 == 0 and size == "4" and not data["history"]:
                    return fake.WRITE
                return fake.REPORT
            return fake.FINAL if data["history"] or k == "A" else fake.DELEGATE

        return answer

    case = "counter" if row.counter else "c7" if row.c7 else "ordinary"
    for k, meter in meters.items():
        meter.engine = fake.Synthetic(v.rollout, policy(k), split=row.split, case=case)
    factory = meters["4"].engine
    return run_pair(NS(rollout=v.rollout, harness=factory.h), meters, factory.row, i, prompt, router)


class Stub:
    def __init__(self, size):
        self.size = size

    def generate(self, messages, **opts):
        assert messages[0]["role"] == "user"
        return dict(prompt_ids=[1], generated_ids=[int(self.size)])

    def digest(self):
        return dict(base=self.size * 64, tokenizer="a" * 64)


def run_fake(root, rows, v, n=1, expand=True):
    def run_one(j):
        run.run_node(root, j, list("01234567"), plan(rows), v, rows)

    def mock_engines(*args):
        return contextlib.nullcontext({k: Stub(k) for k in sched.SIZES})

    # Do not patch global output descriptors in concurrent tests.
    with (
        patch.object(run.pp, "quiet", contextlib.nullcontext),
        patch.object(run.src, "project"),
        patch.object(run.dual_models, "engines", mock_engines),
        patch.object(run, "run_pair", lambda *args: synthetic_pair(*args, expand=expand)),
        ThreadPoolExecutor(max_workers=n) as pool,
    ):
        list(pool.map(run_one, range(n)))


def read_return(root):
    with zipfile.ZipFile(root / "return.zip") as z:
        assert sorted(z.namelist()) == ["analysis.json", "summary.json"]
        data = b"".join(z.read(k) for k in z.namelist())
        assert not any(
            s.encode() in data
            for s in (fake.SECRET, fake.RECEIPT, fake.ROLE, fake.BODY, str(root), "/unused")
        )
        return json.loads(z.read("summary.json")), json.loads(z.read("analysis.json"))


class Runner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = run.pp.modules(run.REPO)
        cls.all_rows = run.src.plan(cls.v)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "batch"
        self.rows = {k: self.all_rows[k] for k in ("PF01", "PF02", "TD01")}
        self.plan = plan(self.rows)
        run.initialize(self.root, self.plan)

    def test_prepare_pins_environment_and_stops_drift(self):
        dest = self.root.parent / "new"
        models = self.root.parent / "models"
        models.mkdir()
        args = NS(mode="prepare", out=dest, models=models, nodes=12)
        with (
            patch.object(run.src, "project"),
            patch.object(run.src, "versions", return_value={"python": "tested"}),
            patch.object(run.dual_models, "verify", return_value=self.plan["models"]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            run.prepare(args)
            p, _, rows = run.read_plan(dest)
            self.assertEqual(p["structure"]["base_slots"], 640)
            self.assertEqual(len(rows), 40)
            self.assertEqual(p["nodes"], 12)
            with self.assertRaisesRegex(ValueError, "new external output"):
                run.prepare(args)
            with (
                patch.object(run.src, "revision", return_value="changed"),
                self.assertRaisesRegex(ValueError, "batch version"),
            ):
                run.read_plan(dest)
            with (
                patch.object(run.src, "versions", return_value={}),
                self.assertRaisesRegex(ValueError, "environment"),
            ):
                run.read_plan(dest)
            args.out = self.root / "nested"
            with self.assertRaisesRegex(ValueError, "nest"):
                run.prepare(args)
            with (
                patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}),
                self.assertRaisesRegex(ValueError, "exclusive"),
            ):
                run.node(dest, 0)
            self.assertEqual(list((dest / "attempts").iterdir()), [])

    def test_exact_grid(self):
        a, b = sched.grid(self.all_rows), sched.grid(self.all_rows, True)
        self.assertEqual((len(a), len(b)), (320, 192))
        self.assertEqual(len(set(map(sched.tag, a + b))), 512)
        self.assertTrue(all(j[1] in (16, 17) for j in a))
        self.assertTrue(all(j[0].startswith("P") and 18 <= j[1] <= 23 for j in b))
        self.assertEqual(len({x.family for x in self.all_rows.values()}), 20)

    def test_paused_and_exclusive(self):
        (self.root / "PAUSE").touch()
        self.assertFalse(sched.claim(self.root, self.rows, "node"))
        with self.assertRaises(ValueError):
            results.collect(self.root, self.plan, self.rows)
        (self.root / "PAUSE").unlink()
        with run.g02.locked(self.root / "run.lock", False):
            with self.assertRaises(ValueError):
                with run.g02.locked(self.root / "run.lock", True):
                    self.fail()
        with self.assertRaises(FileExistsError):
            run.initialize(self.root, self.plan)

    def test_full_chain(self):
        with contextlib.redirect_stdout(io.StringIO()):
            run_fake(self.root, self.rows, self.v, 2)
            results.collect(self.root, self.plan, self.rows)
        meta, report = read_return(self.root)
        self.assertTrue(meta["expansion"]["expand"])
        self.assertEqual(
            (meta["prefixes"], meta["terminal_slots"], meta["paired_handoffs"]), (72, 144, 36)
        )
        self.assertEqual(meta["generated_terminal_paths"], 108)
        self.assertEqual(meta["task_tokens"]["requests"], 72 + 36 * 4 + 9)
        self.assertEqual(
            meta["all_recorded_tokens"]["requests"], meta["task_tokens"]["requests"] + 2 * 32
        )
        self.assertEqual(sum(s["positions"] for s in report["strata"]), 144)
        self.assertEqual(meta["status"], "complete")
        self.assertFalse(sched.available(self.root, self.rows))
        with self.assertRaisesRegex(ValueError, "sealed"):
            results.collect(self.root, self.plan, self.rows)

    def test_recovery_recomputes_gate_and_keeps_costs(self):
        # Lose a receipt for just one P main job. All prior extras depend on that job.
        with contextlib.redirect_stdout(io.StringIO()):
            run_fake(self.root, self.rows, self.v)
        old = next((self.root / "receipts").glob("*.json"))
        retained = run.files.read(old)
        backup = old.read_bytes()
        old.unlink()
        with self.assertRaisesRegex(ValueError, "receipt"):
            results.collect(self.root, self.plan, self.rows)
        self.assertFalse((self.root / "return.zip").exists())
        old.write_bytes(backup)
        job = ("PF01", 16, "B", "4")
        name = sched.tag(job)
        lost = "11-aaaaaaaaaaaa"
        run.files.write_once(
            self.root / "attempts" / (lost + ".json"), dict(owner=lost, batch="synthetic")
        )

        def reissue(file, record):
            file.unlink()
            run.files.write_once(file, record)

        owner_file = self.root / "claims" / name / "owner.json"
        reissue(owner_file, dict(run.files.read(owner_file), owner=lost))
        f = sched.path(self.root, job)
        b = run.files.read(f)
        reissue(f, dict(b, owner=lost))
        retained["completed"].remove(name)
        for k in run.pp.TOKENS:
            retained["usage"][k] -= b["usage"][k]
        reissue(old, retained)
        report = sched.recover(self.root, self.rows, "synthetic")
        self.assertEqual(report["dependent"], 48)
        self.assertEqual(report["unverified"], 1)
        self.assertFalse((self.root / "expansion.json").exists())
        with contextlib.redirect_stdout(io.StringIO()):
            run_fake(self.root, self.rows, self.v, expand=False)
            results.collect(self.root, self.plan, self.rows)
        meta, _ = read_return(self.root)
        self.assertEqual(meta["status"], "complete_after_retry")
        self.assertFalse(meta["process_timing_complete"])
        self.assertFalse(meta["expansion"]["expand"])
        self.assertEqual(meta["terminal_slots"], 48)
        self.assertGreater(meta["all_recorded_tokens"]["requests"], meta["task_tokens"]["requests"])
        self.assertTrue(meta["token_total_is_lower_bound"])
        self.assertEqual(meta["recovered_orphan_tokens"], b["usage"])
        totals = run.pp.totals(
            [run.files.read(p)["usage"] for p in (self.root / "receipts").glob("*.json")]
        )
        self.assertEqual(
            meta["all_recorded_tokens"]["requests"], totals["requests"] + b["usage"]["requests"] + 64
        )

    def test_missing_verified_block_keeps_original_cost(self):
        with contextlib.redirect_stdout(io.StringIO()):
            run_fake(self.root, self.rows, self.v, expand=False)
            sched.path(self.root, ("TD01", 16, "B", "4")).unlink()
            self.assertEqual(sched.recover(self.root, self.rows, "synthetic")["unverified"], 1)
            run_fake(self.root, self.rows, self.v, expand=False)
            results.collect(self.root, self.plan, self.rows)
        meta, _ = read_return(self.root)
        self.assertEqual(meta["lost_verified_files"], 1)
        self.assertEqual(meta["recovered_orphan_tokens"], run.pp.usage())
        self.assertEqual(
            meta["all_recorded_tokens"]["requests"], meta["task_tokens"]["requests"] + 64 + 5
        )

    def test_reject_shared_safety_families(self):
        rows = {k: NS(split="P", family="F01") for k in ("PF01", "PF02")}
        with self.assertRaisesRegex(ValueError, "one task per family"):
            sched.signal({}, rows)

    def test_slurm_stub_and_guards(self):
        env = dict(
            os.environ, OUT=str(self.root), SLURM_JOB_ID="fake", SLURM_JOB_NUM_NODES="12", NODES="12"
        )
        stub = """srun() { touch "$OUT/PAUSE"; }
            python() { return 87; }
            source "$0" slurm"""
        script = run.HERE / "g03.sh"
        for count, rc in (("13", 2), ("12", 0)):
            p = subprocess.run(
                ["bash", "-c", stub, str(script)],
                env=dict(env, NODES=count),
                capture_output=True,
                text=True,
            )
            self.assertEqual(p.returncode, rc, p.stderr)
        self.assertIn("PAUSED", p.stdout)
        self.assertFalse((self.root / "return.zip").exists())
