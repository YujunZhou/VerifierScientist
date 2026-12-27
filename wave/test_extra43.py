"""CPU 合成回归。固定旧版计划和不同的检出目录，不加载真实作业、权重或题目。"""

import fcntl
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import flow43 as c
import test_archive
import test_roster43 as plain
import test_run04
import test_series


def _plain(rows, job):
    _, alias, _ = job
    row = rows[alias]
    case = "c7" if row.c7 else "counter" if row.counter else "ordinary"
    x = plain.Fixture(split=row.split, case=case)
    x.row.domain, x.row.alias, x.row.family = row.domain, alias, row.family
    x.v.join_key = b"synthetic-test"
    meters = {k: plain.Meter(engine) for k, engine in x.engines.items()}
    data = c.roster43.execute(x.v, meters, {alias: x.row}, job)
    for m in data.values():
        m["Y"] = None if alias in ("TF03", "TF05") else 0.5
        if alias.startswith("P"):
            m["effect"] = {
                "D": 0,
                "item": 0,
                "role": 0,
                "matched": 0,
                "attempts": 0,
                "written": 0,
                "extra": 0,
                "duplicate": 0,
                "other_writes": m["writes"],
            }
    return data, {k: m.counts for k, m in meters.items()}


def _pilot(rows, job, seen):
    meters = {s: c.guided.Meter(None) for s in "49"}

    def guided(m, x, s, **kw):
        return m.engine.generate(x, json_schema=s, **kw)

    with patch.object(c.guided.Meter, "_guided", guided):
        data = test_series.simulation(None, meters, rows, job)
    if job[0] != "F9":
        return data, {k: m.counts for k, m in meters.items()}
    # 合成一个可解析的首采截断。分配模拟续流使实调总数为 330，生产检查不打补丁。
    data["pairs"][0][2]["first"][0]["truncated"] = 1
    tails = [m for g in data["pairs"] for a in g for pair in a["outcomes"] for m in pair]
    n, rem = divmod(330 - seen - 12, len(tails))
    for i, m in enumerate(tails):
        calls = n + (i < rem)
        m.update(router_turns=calls + 1, calls=m["worker_calls"] + calls - 1)
        m["router_usage"] = {"requests": calls, "prompt_tokens": calls * 8, "generated_tokens": calls * 2}
    return data, c.study.validate(data, rows, job)


def build(root):
    """生成可直接供读取器使用的合成 8 + 112 块。只接受新目录。"""
    root.mkdir()
    write = c.files.write_once
    source = "d" * 24
    write(
        root / "decision.json", {"batch": source, "scope": "core", "diagnostic": "a" * 64, "prior": False}
    )
    for scope, nodes in (("core", 1), ("plain", 6)):
        base = root / scope
        keys, _, rows, jobs = c.inventory(scope)
        plan = test_run04.fake_plan(jobs, nodes)
        plan.update(keys)
        plan.update(
            head="fd2fcd413ed46a9a9b21551ec86a9fe24185733f",
            batch="9e0353e4" + "a" * 16 if scope == "plain" else "b" * 24,
            repo=str(root / "other-checkout"),
            join_key="cd" * 32,
            versions={"runtime": "synthetic-test"},
        )
        c.run.initialize(base, plan)
        if scope == "core":
            jobs = c.pilot(jobs)
        receipts = [test_archive._receipt(plan, i) for i in range(nodes)]
        seen = 0
        for i, (name, job) in enumerate(jobs.items()):
            r = receipts[i % nodes]
            owner = r["owner"]
            folder = base / "claims" / name
            folder.mkdir()
            write(folder / "owner.json", {"job": name, "owner": owner, "start": 102.0})
            if scope == "plain":
                data, cost = _plain(rows, job)
            else:
                data, cost = _pilot(rows, job, seen)
                if job[0] == "E4":
                    seen += sum(
                        part[k]["router_usage"]["requests"]
                        for part in data.values()
                        if part
                        for k in ("94", "99")
                    )
            usage = c.run.pp.totals(cost.values())
            block = {
                "name": name,
                "batch": plan["batch"],
                "owner": owner,
                "usage": usage,
                "cost": cost,
                "seconds": 1.0,
                "data": data,
            }
            c.suite(scope).check_block(block, plan, rows, name, job)
            write(base / "blocks" / (name + ".json"), block)
            r["completed"].append(name)
            r["usage"] = c.run.pp.totals([r["usage"], usage])
        for r in receipts:
            filename = r["owner"] + ".json"
            write(base / "attempts" / filename, {k: r[k] for k in ("owner", "batch", "start")})
            write(base / "receipts" / filename, r)
        if scope == "core":
            (base / "PAUSE").touch()
        else:
            write(
                root / "READY.json",
                {
                    "scope": scope,
                    "batch": plan["batch"],
                    "nodes": nodes,
                    "source_batch": source,
                    "plan_digest": c.files.digest(plan),
                },
            )
            with redirect_stdout(io.StringIO()):
                c.run.collect(base, plan, rows, jobs, suite=c.suite(scope))


def arm(b, wrong, e):
    return {
        "unknown_recipient": wrong,
        "C": 0.2 + e * 0.5,
        "Y": 0.3,
        "worker_calls": e,
        "handoff_no_direct": e,
        "B": b,
        "WB": b * e,
        "clean": e,
        "effect": {"D": e, "extra": 0, "role": e},
    }


class Statistics(unittest.TestCase):
    def test_joint(self):
        import extra43 as r

        records = [("PF01", arm(0, 1, 0), arm(1, 0, 1)), ("PF02", arm(1, 0, 1), arm(0, 0, 1))]
        rows = {i: NS(family=i) for i, _, _ in records}
        g = r.summarize(rows, records, True)
        self.assertEqual(g["wrong10"], [1, 1, 1, 0.25, 0.0, 1, 1])
        self.assertEqual(g["B_new_lost"], [1, 1])
        self.assertEqual(g["WB_new_lost"], [1, 1])
        self.assertEqual(g["J_list"], [2, 2, 2, 2, 1, 1])
        self.assertEqual(g["J_raw"], [2, 1, 1, 1, 0, 0])
        self.assertAlmostEqual(g["delta"][3], 0.25)
        records[0][2]["effect"].update(extra=3, role=0)
        self.assertEqual(r.summarize(rows, records, True)["D_overlap_list"], [1, 0, 0, 0, 0, 0, 0, 1])
        records[0][2]["Y"] = records[0][1]["Y"] = None
        self.assertIsNone(r.summarize(rows, records, True)["delta"][2])

    def test_families_and_missing(self):
        import extra43 as r

        a, b = arm(0, 1, 0), arm(0, 0, 1)
        for m in (a, b):
            for field in ("Y", "B", "WB", "effect"):
                del m[field]
            m["Y"] = None
        rows = {key: NS(family=family) for key, family in (("t", 1), ("u", 1), ("v", 2))}
        g = r.summarize(rows, [("t", a, b), ("u", b, b), ("v", b, a)], False)
        self.assertEqual(g["C_Y_n"], [3, 0])
        self.assertEqual(g["wrong10"][3], 0.125)
        self.assertEqual(g["wrong01"][3], -0.25)
        self.assertEqual(g["delta"], [-0.125, None])
        self.assertNotIn("B_new_lost", g)

    def test_cut(self):
        import extra43 as r

        m = {"phase": "router", "truncated": 1, "valid": 0}
        d = {"94": {"turns": [m], "replayed_requests": 0}, "99": {"turns": [m], "replayed_requests": 1}}
        f = {"first": [{"truncated": 0, "valid": 1}] * 2, "outcomes": [[{"router_usage": {"requests": 2}}]]}
        jobs = {"E": ("E4", "TF01", 80), "F": ("F9", "PD01_PD04", 200)}
        data = {"E": {"main": d, "repeat": None}, "F": {"pairs": [[f]]}}
        self.assertEqual(r.find_cut(jobs, data, 5, 1)["origin"], "E4")
        m["truncated"] = 0
        self.assertEqual(r.find_cut(jobs, data, 5, 1)["origin"], "F9_tail_by_subtraction")
        with self.assertRaises(ValueError):
            r.find_cut(jobs, data, 6, 1)


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name).resolve() / "synthetic-private"
        build(cls.root)

    def run_reader(self, expected):
        proc = subprocess.run(
            [sys.executable, "-B", str(Path(__file__).with_name("extra43.py"))],
            env=dict(os.environ, CHAIN_OUT=str(self.root), CUDA_VISIBLE_DEVICES=""),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertFalse(bool(proc.stderr))
        self.assertEqual(proc.returncode, expected)
        if expected:
            self.assertTrue(proc.stdout == "EXTRA43_INCOMPLETE\n")
        for private in ("synthetic-", "cd" * 32, "9e0353e4", "TF03", str(self.root), "/"):
            self.assertFalse(private in proc.stdout)
        return proc.stdout

    def test_read_only(self):
        before = test_archive.snapshot(self.root)
        text = self.run_reader(0)
        self.assertTrue(before == test_archive.snapshot(self.root))
        lines = text.splitlines()
        self.assertEqual(len(lines), 12)
        self.assertEqual((lines[0], lines[-1]), ("EXTRA43_BEGIN", "EXTRA43_END"))
        for line in lines[2:10]:
            layer, _, raw = line.split()
            record = json.loads(raw)
            if layer == "TF":
                self.assertEqual(record["C_Y_n"], [24, 22])
                self.assertEqual(record["C_Y_families"], [8, 8])
                self.assertTrue(record["TF_expected"])
            if layer.startswith("T"):
                self.assertNotIn("J_list", record)
                self.assertNotIn("B_new_lost", record)
        pilot = json.loads(lines[-2].split()[-1])
        self.assertEqual(pilot["origin"], "F9_first")
        self.assertEqual(sum(pilot["E4_F9first_F9tail"]), 330)
        self.assertEqual(pilot["F9_first_n_valid_cut"], [12, 12, 1])

    def test_different_head_and_fail_closed(self):
        import extra43 as r

        with patch.object(c.run.src, "revision", return_value="e" * 40):
            self.assertTrue(r.report(self.root).endswith("EXTRA43_END"))
        with (self.root / "core" / "run.lock").open("rb") as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            self.run_reader(1)
        marker = self.root / "core" / "PAUSE"
        marker.unlink()
        try:
            self.run_reader(1)
        finally:
            marker.touch()

    def test_inconsistent_archive(self):
        # 改写仅限本测试新建的临时合成记录。
        for filename, key in (("core/batch.json", "head"), ("plain/SEALED.json", "report")):
            path = self.root / filename
            original = path.read_bytes()
            record = c.files.read(path)
            try:
                record[key] = "synthetic-private"
                path.unlink()
                c.files.write_once(path, record)
                self.run_reader(1)
            finally:
                path.write_bytes(original)

    def test_refuses_claim_link(self):
        claim = next((self.root / "core" / "claims").iterdir())
        copy = self.root / "synthetic-backup"
        claim.rename(copy)
        try:
            claim.symlink_to(copy, target_is_directory=True)
            self.run_reader(1)
        finally:
            claim.unlink(missing_ok=True)
            copy.rename(claim)


if __name__ == "__main__":
    unittest.main()
