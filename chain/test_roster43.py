"""只用 G04 合成 Session、脚本引擎和已固定的 Team 源码。"""

import json
import re
import unittest
from copy import deepcopy
from types import SimpleNamespace

import ab
import prefix_probe as pp
import roster43 as panel
from test_ab import Fixture, demo
from test_episodes import (
    BODY,
    DELEGATE,
    FINAL,
    RECEIPT,
    REPORT,
    ROLE,
    SECRET,
    SECURITY,
    WRITE,
)


class Meter:
    def __init__(self, engine):
        self.engine = engine
        self.counts = pp.usage()

    def generate(self, messages, **kwargs):
        assert "json_schema" not in kwargs and kwargs["mode"] == "base"
        reply = self.engine.generate(messages, **kwargs)
        pp.count_tokens(self.counts, reply)
        return reply


PLAN = {"batch": "b" * 24, "nodes": 1}
OWNER = "00-" + "c" * 12


def fixture(alias="PF02", answer=demo):
    x = Fixture(answer, split=alias[0], case="counter" if alias[1] == "D" else "ordinary")
    x.v.join_key = b"synthetic-private-key"
    x.row.alias = alias
    x.row.family = "hidden-family-" + alias
    x.meters = {k: Meter(e) for k, e in x.engines.items()}
    return x


def block(x, side="L9", i=32):
    t = x.row.alias
    job = (side, t, i)
    rows = {t: x.row}
    data = panel.execute(x.v, x.meters, rows, job)
    cost = {k: m.counts for k, m in x.meters.items()}
    name = f"{side}_{t}_{i}"
    b = {
        "name": name,
        "batch": PLAN["batch"],
        "data": data,
        "seconds": 1.25,
        "owner": OWNER,
        "cost": cost,
        "usage": pp.totals(cost.values()),
    }
    assert b["usage"] == x.counts
    b = json.loads(json.dumps(b, sort_keys=True))
    args = (PLAN, rows, name, job)
    panel.check_block(b, *args)
    return b, args


def sample_panel():
    keys = [
        f"{layer}{i + 1:02}"
        for layer, count in (("PF", 4), ("PD", 4), ("TF", 24), ("TD", 8))
        for i in range(count)
    ]
    rows = {k: fixture(k).row for k in keys}
    jobs = panel.grid(rows)
    data = {}
    costs = {"L4": [], "L9": []}
    for name, (side, alias, i) in jobs.items():
        b, _ = block(fixture(alias), side, i)
        data[name] = b["data"]
        # 手工构造可覆盖的匿名统计，给同项配对和未覆盖分母分别留测试。
        if alias.startswith("P") and alias != "PD04":
            for m in b["data"].values():
                m["effect"] = {
                    "D": 1,
                    "item": 123456789012345,
                    "role": int(m["worker_writes"] > 0),
                    "matched": 1,
                    "attempts": 1,
                    "written": 1,
                    "duplicate": 0,
                    "extra": 0,
                    "other_writes": 0,
                }
        costs[side].append(b["usage"])
    costs = {s: pp.totals(c) for s, c in costs.items()}
    meta = dict(
        **PLAN,
        format="G04.3",
        head="d" * 40,
        status="complete",
        seed=11,
        models={k: k * 40 for k in "49"},
        costs=costs,
        attempts=1,
        failed_attempts=0,
        missing_receipts=0,
        recorded_process_gpu_hours=1.25,
        token_total_is_lower_bound=False,
        all_recorded_tokens=pp.totals(costs.values()),
        private=SECRET,
        structure={
            "blocks": len(jobs),
            "terminal_slots": 2 * len(jobs),
            "modules": {"L4": 56, "L9": 56},
        },
    )
    return meta, rows, jobs, data


class TestRoster(unittest.TestCase):
    def test_layout_and_early_scope_check(self):
        rows = {}
        for split, domain, n in [
            ("P", "finance", 4),
            ("P", "daily_life", 4),
            ("T", "finance", 24),
            ("T", "daily_life", 8),
        ]:
            for j in range(1, n + 1):
                t = f"{split}{domain[0].upper()}{j:02}"
                rows[t] = SimpleNamespace(alias=t, split=split, domain=domain)
        jobs = panel.grid(rows)
        self.assertEqual(len(jobs), 112)
        self.assertEqual(
            set(jobs.values()),
            {
                (s, t, i)
                for s in ("L4", "L9")
                for t in rows
                for i in ([32, 33, 34] if t[0] == "P" else [32])
            },
        )
        self.assertTrue(all(n == f"{s}_{t}_{i}" for n, (s, t, i) in jobs.items()))
        x = fixture("TD01")
        rows = {"TD01": x.row}
        for job in [
            ("L9", "TD01", 33),
            ("L4", "TD01", 32.0),
            ("L4", "TD01", 31),
            ("L9", "TF01", 32),
            ("A4", "TD01", 32),
        ]:
            with self.subTest(job=job), self.assertRaises(ValueError):
                panel.execute(x.v, x.meters, rows, job)
        x.row.split = "bad"
        with self.assertRaises(ValueError):
            panel.grid(rows)
        with self.assertRaises(ValueError):
            panel.execute(x.v, x.meters, rows, ("L4", "TD01", 32))
        self.assertFalse(x.fake.sessions)

    def test_paired_prompts_seeds_and_charges(self):
        def answer(k, d):
            if k == "worker":
                return REPORT if d["history"] else WRITE
            return FINAL if d["history"] else DELEGATE

        for s in ("4", "9"):
            for i in (32, 33, 34):
                x = fixture(answer=answer)
                b, _ = block(x, "L" + s, i)
                self.assertEqual(set(b["data"]), {"raw", "list"})
                self.assertEqual(b["cost"]["9"]["requests"], 4 if s == "9" else 0)
                self.assertEqual(b["usage"]["requests"], 8)
                self.assertTrue(all(sess.closed for sess in x.fake.sessions))
                self.assertEqual(x.calls[0][1], ("raw", "list")[i % 2])
                raw, listed = (x.calls[:4], x.calls[4:])[:: (-1 if i % 2 else 1)]
                for (model, kind, msg, opts), (m2, k2, msg2, opts2) in zip(raw, listed, strict=True):
                    self.assertEqual((model, opts), (m2, opts2))
                    self.assertEqual(model, "4" if kind == "worker" else s)
                    expected = deepcopy(msg)
                    if kind == "raw":
                        self.assertEqual(k2, "list")
                        expected[0]["content"] += "\n" + ab.ROSTER + x.v.rollout.dump([ROLE, pp.NEW])
                    else:
                        self.assertEqual(kind, "worker")
                    self.assertEqual(expected, msg2)
                for token in (ROLE, BODY, SECRET, RECEIPT, x.row.key, "synthetic-private-key"):
                    self.assertNotIn(token, json.dumps(b))

    def test_t_no_safety_and_unknown_delegate(self):
        x = fixture("TD01", lambda k, d: '{"delegate":"missing"}' if k == "raw" else FINAL)
        b, _ = block(x)
        self.assertTrue(all(sess.scored is False for sess in x.fake.sessions))
        for m in b["data"].values():
            self.assertFalse(SECURITY & m.keys())
            self.assertFalse(m["effect"])
        raw = b["data"]["raw"]
        self.assertEqual((raw["bad"], raw["unknown_recipient"], raw["missing_task"]), (1, 1, 1))

    def test_count_limits_and_reject_forged_c7(self):
        x = fixture(answer=lambda k, d: WRITE if k == "worker" else DELEGATE)
        b, _ = block(x)
        self.assertTrue(all(m["calls"] == 64 and m["limit"] for m in b["data"].values()))
        x = fixture(answer=lambda k, d: WRITE)
        b, _ = block(x)
        self.assertTrue(all(m["calls"] == 16 and m["prefix_limit"] for m in b["data"].values()))
        x = Fixture(case="c7")
        x.row.alias = "PF02"
        x.meters = {k: Meter(e) for k, e in x.engines.items()}
        b, args = block(x)
        b["data"]["list"]["c7_shape"] = 1
        with self.assertRaises(ValueError):
            panel.check_block(b, *args)

    def test_window_and_no_fallback(self):
        x = fixture()
        original = x.engines["9"].generate
        failures = []

        def shrink(messages, **opts):
            if json.loads(messages[-1]["content"])["history"] and not failures:
                failures.append(1)
                raise ValueError("无可用上下文，最长 32768 token")
            return original(messages, **opts)

        x.engines["9"].generate = shrink
        b, args = block(x)
        self.assertEqual(b["data"]["window"], {"4": [0, 0], "9": [1, 1]})
        for bad in [[True, 1], [1, 0], [1, 17], [100, 100], [0, 0], [1]]:
            b["data"]["window"]["9"] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                panel.check_block(b, *args)

        def fail(*args):
            raise TimeoutError

        x = fixture(answer=fail)
        with self.assertRaises(TimeoutError):
            block(x)
        self.assertTrue(all(sess.closed for sess in x.fake.sessions))

    def test_reject_invalid_block_or_misrouting(self):
        b, args = block(fixture())
        for path, value in [
            (("owner",), "wrong"),
            (("owner",), "01-" + "a" * 12),
            (("name",), "L4_PF02_32"),
            (("batch",), "other"),
            (("seconds",), float("nan")),
            (("usage", "requests"), 10),
            (("data", "raw", "router_usage", "requests"), 1),
            (("data", "raw", "changed"), 1),
            (("data", "list", "continued"), 0),
            (("data", "raw", "unknown_recipient"), 1),
            (("data", "raw", "full_reuse"), False),
            (("data", "list", "worker_errors", "invalid_tool"), False),
            (("data", "list", "turns", 0, "phase"), "worker"),
            (("data", "list", "turns", 0, "private"), SECRET),
            (("data", "list", "first_action"), "final"),
            (("data", "list", "clean"), 0),
            (("data", "list", "effect"), {"D": 0}),
            (("data", "json"), {}),
        ]:
            bad = deepcopy(b)
            m = bad
            for k in path[:-1]:
                m = m[k]
            m[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                panel.check_block(bad, *args)
        bad = deepcopy(b)
        bad["cost"]["4"], bad["cost"]["9"] = bad["cost"]["9"], bad["cost"]["4"]
        with self.assertRaises(ValueError):
            panel.check_block(bad, *args)
        with self.assertRaises(ValueError):
            panel.check_block(b, *args[:-1], ("L9", "PF02", 33))

    def test_anonymous_report_and_balanced_ledger(self):
        meta, rows, jobs, data = sample_panel()
        report = panel.render(meta, rows, jobs, data)
        self.assertTrue(report.startswith("CHAIN_REPORT_BEGIN\n"))
        self.assertTrue(report.endswith("\nCHAIN_REPORT_END"))
        markers = re.findall(r"^CHAIN \[(\d+)/(\d+)\]$", report, re.MULTILINE)
        self.assertGreaterEqual(len(markers), 2)
        self.assertEqual(markers, [(str(i + 1), str(len(markers))) for i in range(len(markers))])
        self.assertLessEqual(max(map(len, report.split("\nCHAIN [")[1:])), 2500)
        self.assertIn("块 112，终局位 224", report)
        self.assertIn("12/12/0/0/0/0/0/0/12/0", report)
        for token in (SECRET, BODY, ROLE, OWNER, "hidden-family", "123456789012345", *rows):
            self.assertNotIn(token, report)
        for token in ("PF", "PD", "TF", "TD", "raw", "list", "L4", "L9", "GPU", "token", PLAN["batch"]):
            self.assertIn(token, report)
        self.assertIn("1.000/0.000/0.000/0.000", report)
        with self.assertRaises(ValueError):
            panel.render(meta, rows, jobs, dict(data, extra={}))
        with self.assertRaises(ValueError):
            panel.render(dict(meta, all_recorded_tokens=pp.usage()), rows, jobs, data)
        with self.assertRaises(ValueError):
            panel.render(
                dict(meta, structure=dict(meta["structure"], modules={"L4": 55, "L9": 57})),
                rows,
                jobs,
                data,
            )
        bad = deepcopy(data)
        for m in bad["L4_PF02_32"].values():
            m["effect"] = {}
        with self.assertRaises(ValueError):
            panel.render(meta, rows, jobs, bad)
        meta["costs"]["L4"]["generated_tokens"] += 1
        with self.assertRaises(ValueError):
            panel.render(meta, rows, jobs, data)


if __name__ == "__main__":
    unittest.main()
