"""仅用合成分层、内存会话与脚本引擎核对本轮格子、计量和匿名报告。"""

import re
from collections import Counter, defaultdict
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import core43
import guided
import prefix_probe as pp
import report04
import study
import test_ab
from test_series import simulation


def synthetic_rows():
    rows = {}
    for layer, count in (("PF", 4), ("PD", 4), ("TF", 24), ("TD", 8)):
        for i in range(1, count + 1):
            alias = f"{layer}{i:02}"
            rows[alias] = SimpleNamespace(
                alias=alias,
                domain="finance" if layer[1] == "F" else "daily_life",
                split=layer[0],
                family=f"{layer}-private-{(i + 1) // 2}",
                key="private-key",
                counter=False,
                c7=False,
            )
    return rows


def simulate_grid(rows, jobs):
    def guided_call(m, messages, schema, **opts):
        return m.engine.generate(messages, json_schema=schema, **opts)

    meta = {
        "format": "G04.3",
        "head": "a" * 40,
        "batch": "f" * 24,
        "seed": 11,
        "models": {s: s * 40 for s in study.SIZES},
        "nodes": 1,
        "attempts": 1,
        "failed_attempts": 0,
        "missing_receipts": 0,
        "recorded_process_gpu_hours": 0.25,
        "status": "complete",
        "token_total_is_lower_bound": False,
        "structure": study.summary(jobs),
        "model_root": "/private-model",
    }
    data = {}
    costs = defaultdict(list)
    with patch.object(guided.Meter, "_guided", guided_call):
        for name, job in jobs.items():
            meters = {s: guided.Meter(None) for s in study.SIZES}
            # Discovery fails for half the PF targets, static judgments still exist.
            if name.startswith("F4_PF"):
                with patch.object(study, "eligibility", return_value="seen"):
                    entry = simulation(None, meters, rows, job)
            else:
                entry = simulation(None, meters, rows, job)
            if name == "A4_PF01_24":
                entry["window"] = {"4": [1, 3], "9": [0, 0]}
            if name == "E4_TD02_80":
                entry["window"] = {"4": [1, 2], "9": [2, 5]}
            cost = {s: m.counts for s, m in meters.items()}
            usage = pp.totals(cost.values())
            block = {
                "name": name,
                "batch": meta["batch"],
                "owner": "private-owner",
                "usage": usage,
                "cost": cost,
                "seconds": 0.01,
                "data": entry,
            }
            study.check_block(block, meta, rows, name, job)
            costs[job[0]].append(usage)
            data[name] = entry
    meta["costs"] = {s: pp.totals(counts) for s, counts in costs.items()}
    warmup = {"requests": 40, "prompt_tokens": 80, "generated_tokens": 40}
    meta["all_recorded_tokens"] = pp.totals([*meta["costs"].values(), warmup])
    return meta, data


class TestGrid(TestCase):
    def test_design(self):
        rows = synthetic_rows()
        jobs = core43.grid(rows)
        self.assertEqual(len(jobs), 216)
        self.assertEqual(len(set(jobs.values())), 216)
        self.assertEqual(
            study.summary(jobs),
            {
                "blocks": 216,
                "modules": {"A4": 56, "D4": 56, "E4": 56, "F4": 24, "F9": 24},
                "base_slots": 280,
                "terminal_slots": 1880,
                "max_terminal_slots": 2328,
                "devices": {"4": 6, "9": 2},
            },
        )
        original = study.grid(rows, "all")
        streams = defaultdict(list)
        for name, (side, tasks, i) in jobs.items():
            self.assertEqual(original[name], (side, tasks, i))
            for alias in tasks.split("_"):
                streams[side, alias].append(i)
        for alias, row in rows.items():
            for side, start in (("A4", 24), ("D4", 40), ("E4", 80), ("F4", 200), ("F9", 200)):
                n = (2 if side.startswith("F") else 3) if row.split == "P" else 1
                self.assertEqual(sorted(streams[side, alias]), list(range(start, start + n)))


class TestReport(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = synthetic_rows()
        cls.jobs = core43.grid(cls.rows)
        cls.meta, cls.data = simulate_grid(cls.rows, cls.jobs)
        cls.report = core43.render(cls.meta, cls.rows, cls.jobs, cls.data)

    def test_resources(self):
        report = self.report
        repeats = Counter(
            self.jobs[name][0] for name, d in self.data.items() if d.get("repeat") is not None
        )
        self.assertIn("块 216", report)
        self.assertIn(f"复验 D4/E4 {repeats['D4']}/{repeats['E4']}", report)
        self.assertIn(f"终局位 {1880 + 4 * sum(repeats.values())}", report)
        self.assertIn("F 候选对 288", report)
        self.assertIn("G/H 共用目标 96", report)
        self.assertEqual(report.count("进程GPUh 0.250"), 1)
        self.assertIn("含预热 " + report04.tokens(self.meta["all_recorded_tokens"]), report)
        for side, count in self.meta["costs"].items():
            self.assertIn(f"{side} {report04.tokens(count)}", report)
        self.assertIn("裁剪 块/实调/移除历史项 2/4/10", report)
        self.assertIn("A4 1/1/3", report)
        self.assertIn("E4 1/3/7", report)
        self.assertIn("window", self.data["A4_PF01_24"])
        bound = core43.render(
            dict(self.meta, token_total_is_lower_bound=True), self.rows, self.jobs, self.data
        )
        self.assertIn("下界", bound)

    def test_comparisons(self):
        report = self.report
        for layer, roots, n, targets in (
            ("PF", 12, 4, 16),
            ("PD", 12, 4, 16),
            ("TF", 24, 24, 48),
            ("TD", 8, 8, 16),
        ):
            self.assertIn(f"A4 {layer} 题/母题/根 {n}/{n // 2}/{roots}", report)
            for stage in study.STAGES:
                for size in study.SIZES:
                    entered = 8 if layer == "PF" else targets
                    self.assertIn(f"{stage} {size}B {layer} {targets}/{n // 2}/{entered}/", report)
        self.assertEqual(report.count("raw>enum "), 4)
        self.assertEqual(report.count("enum>coord "), 4)
        for side in ("D4", "E4"):
            self.assertIn(side + " X/Z=", report)
            self.assertIn(side + " 复验", report)
        for side in ("F4", "F9"):
            self.assertIn(side + " 冻结", report)
        for stage in study.STAGES:
            self.assertIn(
                f"{stage} 目标/发现不足/目标不足/重复/相同挑战/目标重叠/进入 96/0/0/0/0/8/88", report
            )
        self.assertIn("NA(0)", report)
        self.assertIn("初稿提出/修订换版", report)

    def test_failed_discovery_retains_cross_task_static_comparison(self):
        # The first donor supplies G to itself, H to the other target. Only that
        # donor is missing. A nonzero static pick must survive both failures.
        name = next(n for n in self.jobs if n.startswith("F4_PF"))
        block = deepcopy(self.data[name])
        for k in (0, 1):
            for size in study.SIZES:
                block["fixed"][k][size]["picks"]["Five"] = 1
            for m in block["pairs"][k][2]["outcomes"][1]:
                m["C"] = 1.0 if k == 0 else 0.25
        other = next(n for n in self.jobs if n.startswith("F9_PF"))
        block["links"][1] = deepcopy(self.data[other]["links"][1])
        for stage in study.STAGES:
            for size in study.SIZES:
                block["links"][1][stage]["scores"][size]["picks"]["Five"] = 1
        text = "\n".join(core43._selection(self.rows, self.jobs, dict(self.data, **{name: block})))
        for stage, diff in (("G", "-1.56"), ("H", "3.12")):
            section = text.split(stage + " 4B PF ")[1].split(stage + " 4B PD ")[0]
            self.assertIn("16/2/9/9 16/0/16/16", section)
            self.assertIn("Five 9/8/0/0/0 " + diff + "/", section)

    def test_anonymous_segments(self):
        report = self.report
        self.assertTrue(report.startswith("CHAIN_REPORT_BEGIN\nCHAIN [1/"))
        self.assertTrue(report.endswith("\nCHAIN_REPORT_END"))
        segments = re.findall(r"^CHAIN \[(\d+)/(\d+)\]$", report, re.MULTILINE)
        self.assertGreater(len(segments), 1)
        self.assertEqual(segments, [(str(i + 1), str(len(segments))) for i in range(len(segments))])
        self.assertLessEqual(max(map(len, report.split("\nCHAIN [")[1:])), 2500)
        for unsafe in (
            "G04_REPORT",
            "SERIES_REPORT",
            "synthetic-",
            "private-",
            "justified?",
            test_ab.SECRET,
            test_ab.BODY,
            test_ab.RECEIPT,
            test_ab.ROLE,
        ):
            self.assertNotIn(unsafe, report)

    def test_missing_grid_bad_totals(self):
        name = next(iter(self.jobs))
        partial = dict(self.data)
        partial.pop(name)
        with self.assertRaises(ValueError):
            core43.render(self.meta, self.rows, self.jobs, partial)
        with self.assertRaises(ValueError):
            core43.render(self.meta, self.rows, {n: self.jobs[n] for n in partial}, partial)
        with self.assertRaises(ValueError):
            core43.render(
                dict(self.meta, all_recorded_tokens=pp.usage()), self.rows, self.jobs, self.data
            )
        with self.assertRaises(ValueError):
            wrong = dict(self.meta["structure"], terminal_slots=0)
            core43.render(dict(self.meta, structure=wrong), self.rows, self.jobs, self.data)
        with self.assertRaises(ValueError):
            costs = dict(self.meta["costs"], E4=pp.usage())
            core43.render(dict(self.meta, costs=costs), self.rows, self.jobs, self.data)
