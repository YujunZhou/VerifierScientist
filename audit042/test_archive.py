"""G04.2 中断批次的纯合成回归测试。只生成匿名模拟块，不加载真实模型或标签。"""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import launch
import run04 as run
import test_run04
from test_series import simulation

HEAD = "076c377c4cb75453289c071a7511545af7950d76"
DONE = dict(A4=23, A9=80, B4=112, C4=32, C9=32, D4=11, E4=44, F4=4, F9=52)
FAILED = dict(A4=1, D4=1, E4=2, F4=8, F9=4)
SIGNATURE = "ValueError@ab.py+149,episodes.py+149,ab.py+210,sources_g02.py+25"


class Archive(unittest.TestCase):
    def test_interface(self):
        try:
            import audit_source as source
        except ModuleNotFoundError as exc:
            if exc.name != "audit_source":
                raise
            self.fail("缺少只读审计入口 audit_source.open_source")
        self.assertEqual(source.HEAD, HEAD)
        self.assertEqual(source.SIGNATURE, SIGNATURE)
        self.assertEqual(source.DONE, DONE)
        self.assertEqual(Counter(source.FAILED), Counter(FAILED))
        self.assertTrue(callable(source.open_source))
        self.assertTrue(callable(source.report))


def _receipt(plan, i):
    return dict(
        owner=f"{i:02}-{i + 1:012x}",
        batch=plan["batch"],
        start=101.0,
        node=i,
        stage="closed",
        usage=run.pp.usage(),
        warmup_usage=dict(requests=40, prompt_tokens=400, generated_tokens=80),
        completed=[],
        errors=[],
        verified=True,
        success=True,
        models={s: dict(base=m["sha256"], tokenizer=m["tokenizer"]) for s, m in plan["models"].items()},
        checks={
            s: [dict(temperature=t, requests=8, seed=11, matched=True) for t in (0.0, 0.7)] for s in "49"
        },
        grammar={"4": 6, "9": 2},
        seconds=450.0,
        gpu_hours=1.0,
    )


def build(root):
    """在全新目录生成 390 个可核验块、16 个错误领取和 522 个未领取任务。"""
    root = Path(root)
    keys, _, rows, jobs = launch.inventory("all")
    plan = test_run04.fake_plan(jobs, 10)
    plan.update(keys)
    plan.update(
        head=HEAD,
        repo=str(run.REPO),
        batch="ab" * 12,
        join_key="cd" * 32,
        created=100.0,
        versions=dict(sglang="0.5.12", xgrammar="0.2.0", sampler=run.guided.sampler04.PIN),
    )
    run.initialize(root, plan)
    receipts = [_receipt(plan, i) for i in range(10)]
    write = run.files.write_once
    for r in receipts:
        (root / f"node-{r['node']:02}.lock").touch(mode=0o600)
        write(root / "attempts" / (r["owner"] + ".json"), {k: r[k] for k in ("owner", "start", "batch")})

    def guided(m, x, s, **kw):
        return m.engine.generate(x, json_schema=s, **kw)

    totals = Counter()
    completed = failures = 0
    with patch.object(run.guided.Meter, "_guided", guided):
        for name, job in jobs.items():
            side = job[0]
            totals[side] += 1
            if totals[side] > DONE[side] + FAILED.get(side, 0):
                continue
            failed = totals[side] > DONE[side]
            r = receipts[failures % 7 if failed else completed % 10]
            claim = root / "claims" / name
            claim.mkdir(mode=0o700)
            write(claim / "owner.json", dict(owner=r["owner"], job=name, start=102.0))
            if failed:
                err = dict(owner=r["owner"], job=name, error=SIGNATURE)
                write(claim / "failure.json", err)
                if totals[side] == DONE[side] + 1:
                    write(root / "halt" / side, err)
                r["errors"].append(err)
                r.update(success=False, stage="module_error")
                usage = dict(requests=1, prompt_tokens=100, generated_tokens=10)
                failures += 1
            else:
                meters = {s: run.guided.Meter(None) for s in "49"}
                data = simulation(None, meters, rows, job)
                cost = {s: m.counts for s, m in meters.items()}
                usage = run.pp.totals(cost.values())
                block = dict(
                    name=name,
                    batch=plan["batch"],
                    owner=r["owner"],
                    usage=usage,
                    cost=cost,
                    seconds=1.0,
                    data=data,
                )
                launch.check_block(block, plan, rows, name, job)
                write(root / "blocks" / (name + ".json"), block)
                r["completed"].append(name)
                completed += 1
            r["usage"] = run.pp.totals([r["usage"], usage])
    for r in receipts:
        write(root / "receipts" / (r["owner"] + ".json"), r)
    assert (completed, failures, len(jobs) - completed - failures) == (390, 16, 522)
    return plan


def snapshot(root):
    return {
        p.relative_to(root): (
            p.stat().st_mtime_ns,
            sha256(p.read_bytes()).hexdigest() if p.is_file() else None,
        )
        for p in root.rglob("*")
    }


class ReadOnlyArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import audit_source

        cls.source = audit_source
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name) / "run"
        cls.plan = build(cls.root)

    def test_coverage_and_complete_modules(self):
        original = snapshot(self.root)
        with self.source.open_source(self.root) as a:
            self.assertEqual(a.plan, self.plan)
            self.assertEqual((len(a.jobs), len(a.rows)), (928, 40))
            self.assertEqual(Counter(n[:2] for n in a.blocks), DONE)
            self.assertEqual(Counter(n[:2] for n in a.failures), FAILED)
            self.assertFalse(set(a.blocks) & set(a.failures))
            self.assertEqual(len(set(a.jobs) - set(a.blocks) - set(a.failures)), 522)
            text = self.source.report(a)
            for token in ("390/16/522", "A9", "B4", "C4", "C9", "PARTIAL_END"):
                self.assertIn(token, text)
            for side, n in DONE.items():
                bad = FAILED.get(side, 0)
                total = sum(j[0] == side for j in a.jobs.values())
                cost = run.pp.totals([v["usage"] for k, v in a.blocks.items() if k.startswith(side)])
                values = "/".join(str(cost[k]) for k in run.pp.TOKENS)
                self.assertIn(f"{side} {n}/{bad}/{total - n - bad} {values} ", text)
            for side in ("A9", "B4"):
                for layer in ("PF", "PD", "TF", "TD"):
                    roots = sum(j[0] == side and j[1].startswith(layer) for j in a.jobs.values())
                    self.assertIn(f"{side} {layer} 根 {roots}\n", text)
            for side in ("C4", "C9"):
                self.assertIn(f"\n{side}\n", text)
            for side in FAILED:
                for layer in ("PF", "PD", "TF", "TD"):
                    self.assertNotIn(f"{side} {layer} 根 ", text)
            for private in (self.plan["join_key"], str(self.root), "synthetic-", "SERIES_REPORT_END"):
                self.assertNotIn(private, text)
        self.assertEqual(snapshot(self.root), original)

    def test_cost_includes_attempts_and_warmups_once(self):
        with self.source.open_source(self.root) as a:
            net = run.pp.totals([b["usage"] for b in a.blocks.values()])
            expected = dict(
                requests=net["requests"] + 16 + 10 * 40,
                prompt_tokens=net["prompt_tokens"] + 1600 + 10 * 400,
                generated_tokens=net["generated_tokens"] + 160 + 10 * 80,
            )
            self.assertEqual(a.ledger["all_recorded_tokens"], expected)
            self.assertTrue(a.ledger["token_total_is_lower_bound"])
            self.assertEqual(a.ledger["recorded_process_gpu_hours"], 10.0)
            self.assertEqual(a.ledger["failed_attempts"], 7)
            self.assertEqual(a.ledger["missing_receipts"], 0)

    def test_lock(self):
        lock = self.root / "run.lock"
        with run.fleet.locked(lock, False), self.assertRaises((BlockingIOError, ValueError)):
            with self.source.open_source(self.root):
                pass
        with self.source.open_source(self.root), self.assertRaises(ValueError):
            with run.fleet.locked(lock, False):
                pass

    def reject_change(self, path, change):
        # 重算封装校验和，验证业务约束也能独立拦截篡改。
        saved = path.read_bytes()
        record = run.files.read(path)
        change(record)
        try:
            path.unlink()
            run.files.write_once(path, record)
            with self.assertRaises(ValueError):
                with self.source.open_source(self.root):
                    pass
        finally:
            path.write_bytes(saved)

    def test_tampering(self):
        root = self.root
        failure = next((root / "claims").glob("*/failure.json"))
        receipt = root / "receipts" / (run.files.read(failure)["owner"] + ".json")
        block = next((root / "blocks").glob("A4*.json"))
        for path, change in [
            (root / "batch.json", lambda r: r.update(head="0" * 40)),
            (failure, lambda r: r.update(error="ValueError@foreign")),
            (failure.parent / "owner.json", lambda r: r.update(job="foreign")),
            (root / "halt" / "F4", lambda r: r.update(job="foreign")),
            (receipt, lambda r: r.update(verified=False)),
            (receipt, lambda r: r["errors"].pop()),
            (receipt, lambda r: r["completed"].pop()),
            (receipt, lambda r: r.update(grammar={"4": 6, "9": 1})),
            (receipt, lambda r: r.update(usage=run.pp.usage())),
            (block, lambda b: b["usage"].update(requests=0)),
            (block, lambda b: b["data"]["raw"].update(clean=2)),
        ]:
            with self.subTest(record=path.name, line=change.__code__.co_firstlineno):
                self.reject_change(path, change)


if __name__ == "__main__":
    unittest.main()
