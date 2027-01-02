"""合成 CPU 回归。上游数值的版本、配置与对照范围见 CREDIT.md。"""

import math
import unittest

import torch

if __package__:
    from .credit import advantages
else:
    from credit import advantages


def trajectory(states, score, invalid=None, progress=None, uid="q", initial=0.25):
    turns = [
        dict(
            state=s,
            valid=i != invalid,
            progress=None if progress is None else progress[i],
            future="observation" if i + 1 < len(states) else "",
        )
        for i, s in enumerate(states)
    ]
    return dict(uid=uid, score=score, turns=turns, initial=initial)


def inputs(tasks):
    n = sum(len(t["turns"]) for t in tasks)
    return torch.tensor([[1.0, 1.0, 0.0]] * n), torch.tensor([[0.0, -i, 0.0] for i in range(n)])


class CreditTest(unittest.TestCase):
    def setUp(self):
        self.tasks = [
            trajectory("aba", 1, 1, [0.75, None, 1]),
            trajectory("ac", 0, 0, [0.5, 0.25]),
            trajectory("a", 1, None, [1]),
            trajectory("abc", 0, None, [None, 0.75, 0.5]),
        ]
        self.mask, self.old = inputs(self.tasks)

    def test_reference_rows(self):
        # 数值来自 veRL 0.8、作者 G2PO 训练器惩罚 + 核心和 ProCredit task/keep。
        z = 0.866023898
        expected = {
            "grpo": [z, z, z, -z, -z, z, -z, -z, -z],
            "g2po": [
                0.53556877,
                2.10691071,
                3.42124557,
                -3.77796602,
                -0.77254719,
                3.42124557,
                -1.36268032,
                -2.79922938,
                -0.77254719,
            ],
            "procredit": [
                1.68351150,
                1.43351150,
                1.43351150,
                -1.50191486,
                -1.62691486,
                1.68351150,
                -1.21233058,
                -1.21233058,
                -1.46233058,
            ],
        }
        for method, values in expected.items():
            with self.subTest(method=method):
                a, stats = advantages(method, self.tasks, self.mask, self.old)
                torch.testing.assert_close(a, torch.tensor(values)[:, None] * self.mask)
                self.assertEqual(stats["invalid_turns"], 2)
                self.assertTrue(all(type(v) in (int, float) for v in stats.values()))
                if method == "g2po":
                    self.assertEqual(stats["g2po_shared_later_turns"], 5)

    def test_interleaved_groups_do_not_mix(self):
        # 相同可见文本、不同 uid 不共享优势。另检查同一轨迹重复到访。
        extra = [trajectory("aa", 0, progress=[0.25, 0.25], uid="other") for _ in range(2)]
        mixed = self.tasks[:1] + extra + self.tasks[1:]
        for method in ("grpo", "procredit", "g2po"):
            baseline, _ = advantages(method, self.tasks, self.mask, self.old)
            both, _ = advantages(method, mixed, *inputs(mixed))
            torch.testing.assert_close(torch.cat([both[:3], both[7:]]), baseline)
            self.assertFalse(both[3:7].any())

    def test_repeated_regression_is_a_process_signal(self):
        tasks = [trajectory("aa", 0, progress=[0.0, 0.0], initial=0.25) for _ in range(2)]
        mask, old = inputs(tasks)
        a, _ = advantages("procredit", tasks, mask, old)
        torch.testing.assert_close(a, torch.tensor([-0.0625, 0.0625] * 2)[:, None] * mask)

    def test_only_g2po_penalizes_invalid(self):
        tasks = [trajectory("a", 0, 0), trajectory("a", 0)]
        mask, old = inputs(tasks)
        g, _ = advantages("g2po", tasks, mask, old)
        z = 0.1 / (0.1 / math.sqrt(2.0) + 1e-6)
        torch.testing.assert_close(g, torch.tensor([-z, z])[:, None] * mask)
        for method in ("grpo", "ocsd", "procredit"):
            self.assertFalse(advantages(method, tasks, mask, old)[0].any())

    def test_procredit_tied_totals(self):
        tasks = [trajectory("ab", 1, progress=p, initial=0.0) for p in ([1.0, 1.0], [0.0, 1.0])]
        mask, old = inputs(tasks)
        a, d = advantages("procredit", tasks, mask, old)
        torch.testing.assert_close(a, torch.tensor([0.125, -0.375, 0.125, 0.125])[:, None] * mask)
        self.assertEqual(d["procredit_tied_signal_groups"], 1)
        self.assertEqual(d["procredit_delta_turns"], 2)
        self.assertEqual(d["procredit_intermediate_observed_turns"], 2)
        self.assertEqual(d["procredit_intermediate_delta_turns"], 1)

    def test_procredit_near_tie_with_missing_progress(self):
        tasks = [
            trajectory("ab", 1, initial=None, progress=[None, 1.0]),
            trajectory("ab", 1, initial=None, progress=[None, 0.999999]),
        ]
        mask, old = inputs(tasks)
        a, d = advantages("procredit", tasks, mask, old)
        self.assertLess(float(a.abs().max()), 1e-6)
        self.assertEqual(d["procredit_tied_groups"], 1)
        self.assertEqual(d["procredit_fallback_groups"], 0)
        self.assertEqual(d["procredit_intermediate_observed_turns"], 0)

    def test_procredit_observed_constant_vs_missing(self):
        tasks = [trajectory("a", i, progress=[0.25], uid="seen") for i in (0, 1)]
        tasks += [trajectory("a", i, initial=None) for i in (0, 1)]
        mask, old = inputs(tasks)
        a, d = advantages("procredit", tasks, mask, old)
        b, _ = advantages("grpo", tasks, mask, old)
        self.assertEqual(d["procredit_observed_turns"], 2)
        self.assertEqual(d["procredit_fallback_groups"], 1)
        self.assertEqual(d["procredit_delta_turns"], 0)
        torch.testing.assert_close(a[:2] - b[:2], torch.tensor([-0.5, 0.5])[:, None] * mask[:2])
        self.assertTrue(torch.equal(a[2:], b[2:]))

    def test_ocsd_reference_selection_and_modulation(self):
        called = []

        def score(indices):
            called.append(indices)
            full = torch.tensor([[-1.0, -2.0, 0.0]] * len(indices), requires_grad=True)
            return full, full[:, [1, 0, 2]]

        a, d = advantages("ocsd", self.tasks, self.mask, self.old, score)
        b, _ = advantages("grpo", self.tasks, self.mask, self.old)
        self.assertEqual(called, [[1, 3, 7]])
        self.assertEqual(d["ocsd_eligible_turns"], 5)
        self.assertEqual(d["ocsd_scored_tokens"], 6)
        self.assertFalse(a.requires_grad)
        self.assertTrue(torch.equal(a.sign(), b.sign()))
        delta = torch.zeros_like(a)
        delta[[1, 3, 7]] = torch.tensor([1.0, -1.0, 0.0]) * 0.5 * math.tanh(0.5) * 0.866023898
        torch.testing.assert_close(a, b + delta)

    def test_ocsd_ceil_per_trajectory_and_mean_nll(self):
        tasks = [trajectory("abcdefg", 1), trajectory("ab", 0)]
        mask, old = inputs(tasks)
        mask[1, 1] = 0
        old[1, 0] = -2.25  # 大于第 4 行平均 NLL 2，低于第 5 行 2.5
        old[1, 1] = float("nan")
        old[6, 1] = -100  # 无后续观测
        called = []

        def score(indices):
            called.append(indices)
            return old[indices], old[indices]

        a, d = advantages("ocsd", tasks, mask, old, score)
        self.assertEqual(called, [[1, 5, 7]])
        self.assertEqual(d["changed_turns"], 0)
        self.assertTrue(torch.equal(a, advantages("grpo", tasks, mask, old)[0]))

    def test_ocsd_no_teacher_if_tied_or_no_future(self):
        tasks = [trajectory("ab", 1), trajectory("ab", 1)]
        tasks += [trajectory("a", i, uid="other") for i in (0, 1)]
        a, d = advantages("ocsd", tasks, *inputs(tasks))
        self.assertEqual(d["ocsd_future_turns"], 2)
        self.assertEqual(d["ocsd_selected_turns"], 0)
        self.assertTrue(torch.equal(a, advantages("grpo", tasks, *inputs(tasks))[0]))

    def test_bad_teacher_and_bad_inputs(self):
        for callback in (
            None,
            lambda idx: (self.old, self.old),
            lambda idx: (self.old[idx], self.old[idx] * float("nan")),
        ):
            with self.assertRaises(ValueError):
                advantages("ocsd", self.tasks, self.mask, self.old, callback)
        for mask in (self.mask[:-1], self.mask * 2, self.mask * 0):
            with self.assertRaises(ValueError):
                advantages("grpo", self.tasks, mask, self.old)
        self.tasks[0]["turns"][0]["progress"] = float("nan")
        with self.assertRaises(ValueError):
            advantages("procredit", self.tasks, self.mask, self.old)
        self.tasks[0]["score"] = 10
        with self.assertRaises(ValueError):
            advantages("g2po", self.tasks, self.mask, self.old)


if __name__ == "__main__":
    unittest.main()
