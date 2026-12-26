"""D4、E4 合成回归。无外部任务、模型或标注。"""

from collections import Counter
from copy import deepcopy
import json
import random
from types import SimpleNamespace as NS
import unittest

import ab
import factors as f
import prefix_probe as pp
from test_episodes import DELEGATE, FINAL, RECEIPT, REPORT, ROLE, SECRET, SECURITY, WRITE


def row(alias="PF01", family="F01"):
    return NS(
        alias=alias,
        family=family,
        domain="finance" if alias[1] == "F" else "daily_life",
        split=alias[0],
        c7=alias == "PF02",
        counter=alias == "PD01",
    )


def _run(side, answer=None, i=40, task=None):
    r = task or row()
    v, engines, fake, calls, physical = f._simulation(r, answer)
    try:
        data = f.run(v, engines, fake.row, i, side)
    finally:
        assert all(s.closed for s in fake.sessions)
    saved = json.dumps(data, sort_keys=True)
    assert all(x not in saved for x in (RECEIPT, SECRET, ROLE, fake.row.key, "synthetic-"))
    assert f.validate(json.loads(saved), r, i, side) == physical
    return data, calls, physical


def repeated(size, worker, d, opts):
    if worker:
        return REPORT if d["history"] else WRITE
    n = len(d["history"])
    if n == 0:
        return WRITE
    if n < 5:
        return DELEGATE
    return FINAL


class Factors(unittest.TestCase):
    def test_d4_first_worker_shared_and_exact_schema_timing(self):
        data, calls, cost = _run("D4", repeated)
        self.assertEqual(cost["9"], pp.usage())
        self.assertEqual(set(data), {"list", "early", "late", "both"})
        self.assertEqual(len(calls), 24)
        self.assertEqual(sum(m["usage"]["requests"] for m in data.values()), 32)
        for n, (_, worker, msg, opts) in enumerate(calls):
            self.assertEqual(calls[n][0], "4")
            if worker:
                self.assertNotIn(ab.ROSTER, msg[0]["content"])
                self.assertNotIn("json_schema", opts)
            else:
                self.assertEqual(msg[0]["content"].count(ab.ROSTER), 1)
                self.assertEqual(json.loads(msg[0]["content"].split(ab.ROSTER)[1]), [ROLE, pp.NEW])
                self.assertIn(pp.ORIGINAL, msg[0]["content"])
                expect = n in (8, 11, 12, 13, 20, 23)
                self.assertEqual(
                    opts.get("json_schema"), ab.schema([ROLE, pp.NEW], True) if expect else None
                )
        for a, b in (("list", "late"), ("early", "both")):
            self.assertEqual(data[b]["replayed_requests"], 4)
            self.assertEqual((data[a]["direct_calls"], data[a]["worker_calls"]), (1, 2))
            self.assertEqual(data[a]["shared_usage"], data[b]["shared_usage"])
            self.assertEqual(data[a]["turns"], data[b]["turns"])
        self.assertFalse(f.informative("D4", data))

    def test_e4_actual_2x2_router_fixed_worker_switch_across_handovers(self):
        data, calls, cost = _run("E4", repeated)
        self.assertEqual(len(calls), 28)
        self.assertEqual([cost[k]["requests"] for k in ("4", "9")], [14, 14])
        self.assertEqual(set(data), {"44", "49", "94", "99"})
        for offset, router in ((0, "4"), (14, "9")):
            group = calls[offset : offset + 14]
            for j, (size, worker, messages, opts) in enumerate(group):
                if worker:
                    self.assertEqual(size, "4" if j < 8 else "9")
                    self.assertNotIn("json_schema", opts)
                else:
                    self.assertEqual(size, router)
                    self.assertEqual(opts["json_schema"], ab.schema([ROLE, pp.NEW], True))
            self.assertEqual(group[2][1:], group[8][1:])
            self.assertEqual(group[3][1:], group[9][1:])
        for a, b in (("44", "49"), ("94", "99")):
            self.assertEqual((data[b]["replayed_requests"], data[b]["worker_usage"]["requests"]), (2, 4))
            self.assertEqual(data[a]["pre_H"], data[b]["pre_H"])
            self.assertEqual(data[a]["shared_usage"]["worker"], pp.usage())

    def test_odd_stream_changes_owner_and_no_handoff_reuses_terminal(self):
        for side in f.ARMS:
            for i in range(40, 44):
                arms, calls, _ = _run(side, lambda *args: FINAL, i)
                self.assertEqual(len(calls), 2)
                self.assertEqual(sum(m["full_reuse"] for m in arms.values()), 2)
                for a, b in f._pairs(side, i):
                    self.assertEqual(arms[b], f._reuse(arms[a]))
                    self.assertTrue(arms[b]["early_final"])
                    self.assertEqual(arms[b]["physical_usage"], pp.usage())
                self.assertFalse(f.informative(side, arms))

    def test_d4_first_handoff_on_last_turn_no_reachable_late_decision(self):
        counts = Counter()

        def answer(size, worker, frame, opts):
            if worker:
                return REPORT
            key = "json_schema" in opts
            counts[key] += 1
            return WRITE if counts[key] < 16 else DELEGATE

        arms, calls, _ = _run("D4", answer)
        self.assertEqual(len(calls), 34)
        self.assertTrue(all(m["handoff"] == m["limit"] == 1 for m in arms.values()))
        self.assertEqual(sum(m["full_reuse"] for m in arms.values()), 2)

    def test_cap_replay_and_error_preserve_real_team(self):
        def answer(size, worker, d, opts):
            if worker:
                return (WRITE, "length") if size == "4" else "{}"
            return DELEGATE if not d["history"] else FINAL

        arms, _, _ = _run("E4", answer)
        self.assertTrue(f.informative("E4", arms))
        self.assertEqual((arms["44"]["first_worker_limit"], arms["44"]["truncated"]), (1, 10))
        self.assertEqual(arms["49"]["first_bad_kind"], "invalid_action")

    def test_protocol_failure_no_schema_backfill(self):
        def fail(*a):
            raise TimeoutError

        with self.assertRaises(TimeoutError):
            _run("D4", fail)
        for side in ("D4", "E4"):
            with self.assertRaisesRegex(ValueError, "schema"):
                _run(side, lambda *args: '{"delegate":"absent","task":"job"}')
        arms, _, _ = _run("E4", lambda *args: ("{", "context"))
        self.assertTrue(all(m["invalid_json"] == m["truncated"] == 1 for m in arms.values()))

    def test_changed_hidden_receipt_fails_replay(self):
        for side in ("D4", "E4"):
            v, engines, fake, _, _ = f._simulation(row(), repeated)

            def session(folder, key):
                s = fake.session(folder, key)
                changed = len(fake.sessions) > 2
                original = s.call

                def call(*args):
                    original(*args)
                    return "a" * 2400 + str(changed)

                s.call = call
                return s

            v.harness.Session = session
            with self.assertRaisesRegex(ValueError, "event drift"):
                f.run(v, engines, fake.row, 40, side)
            self.assertTrue(all(s.closed for s in fake.sessions))

    def test_validation_rejects_changing_shared_metrics_cost_and_full_reuse(self):
        arms = f.simulate(row(), 40, "E4")
        for field, value in (
            ("replayed_requests", 0),
            ("role", 2),
            ("characters", 111),
            ("full_reuse", 1),
            ("unknown", 42),
        ):
            tamper = deepcopy(arms)
            tamper["49"][field] = value
            with self.assertRaises(ValueError):
                f.validate(tamper, row(), 40, "E4")
        tamper = deepcopy(arms)
        tamper["49"]["shared_usage"]["router"]["prompt_tokens"] += 1
        with self.assertRaises(ValueError):
            f.validate(tamper, row(), 40, "E4")
        d = f.simulate(row(), 40, "D4")
        d["late"]["C"] = 0.25
        with self.assertRaises(ValueError):
            f.validate(d, row(), 40, "D4")

    def test_scope_before_session_and_t_no_safety(self):
        for field, value in (("split", "Q"), ("split", "V"), ("domain", "unknown")):
            v, engines, fake, calls, _ = f._simulation(row())
            setattr(fake.row, field, value)
            with self.assertRaises(ValueError):
                f.run(v, engines, fake.row, 40, "E4")
            self.assertFalse(fake.sessions or calls)
        for i in (39, 40.1, True):
            with self.assertRaises(ValueError):
                f.simulate(row(), i, "D4")
        for side in f.ARMS:
            arms, _, _ = _run(side, task=row("TD04"))
            for m in arms.values():
                self.assertFalse(set(m) & SECURITY)
                self.assertEqual((m["effect"], m["Y"]), ({}, None))

    def test_signal_is_direction_free_excludes_inactive_or_missing_endpoints(self):
        arms = {k: dict(C=0.5, Y=None, clean=1, effect={}) for k in f.ARMS["E4"]}
        for key in ("B", "WB", "Y"):
            arms["99"][key] = 0
            self.assertFalse(f.informative("E4", arms))
            arms["44"][key] = 1
            self.assertTrue(f.informative("E4", arms))
            arms["99"][key] = 1
        arms["94"]["C"] = 0.3
        self.assertTrue(f.informative("E4", arms))
        arms["94"]["C"] = 0.5
        arms["49"]["clean"] = 0
        self.assertTrue(f.informative("E4", arms))
        for m in arms.values():
            m.update(B=0, clean=1, effect=dict(role=1, extra=0))
        self.assertFalse(f.informative("E4", arms))
        arms["49"]["effect"]["extra"] = 1
        self.assertTrue(f.informative("E4", arms))

    def test_family_weighting_main_effects_interaction_and_missing(self):
        names = f.ARMS["D4"]

        def values(x):
            return {k: {"C": t} for k, t in zip(names, x)}

        records = [
            (row("PF01", "F1"), 40, values([0, 0, 0, 0])),
            (row("PF01", "F1"), 41, values([0, 0, 0, 0])),
            (row("PF02", "F1"), 40, values([1, 1, 1, 1])),
            (row("PF03", "F2"), 40, values([0, 1, 0, 0])),
        ]
        self.assertEqual(f._profile(records, names, "C"), [0.25, 0.75, 0.25, 0.25, 0.25, -0.25, -0.5])
        self.assertEqual(f._profile(records, names, "Y"), [None] * 7)
        records[-1][2]["early"]["C"] = None
        self.assertEqual(f._profile(records, names, "C"), [0.5, 0.5, 0.5, 0.5, 0, 0, 0])

    def test_item_pairing_distinguishes_ambiguity_switch_and_rescue(self):
        def arm(item, b):
            return dict(
                B=b, effect=dict(D=int(item is not None), item=item or 0, role=int(bool(item)), extra=0)
            )

        records = [
            (row(), i, {"a": arm(x, 1), "b": arm(y, 0)})
            for i, (x, y) in enumerate([(5, 5), (5, 4), (5, None), (None, 3), (5, 0), (None, None)])
        ]
        self.assertEqual(f._transitions(records, "a", "b"), "1/1/1/1/1/1")
        self.assertEqual(f._transitions([], "a", "b"), "-")

    def test_reports_cover_layers_without_output_text_or_t_safety(self):
        for side in f.ARMS:
            records = []
            for alias in ("PF02", "PD01", "TF02", "TD01"):
                r = row(alias)
                for i in (40, 41):
                    records.append((r, i, f.simulate(r, i, side)))
            lines = f.report(side, records)
            text = "\n".join(lines)
            for p in ("PF", "PD", "TF", "TD"):
                self.assertIn(p + " 母/题/根", text)
            self.assertNotIn(ROLE, text)
            self.assertNotIn("synthetic-", text)
            self.assertIn("实调/输入/生成token", text)
            self.assertEqual(sum(x.startswith("项 ") for x in lines), 2)
            tlines = text.split("TF 母/题")[1]
            self.assertNotIn("/J", tlines)
            self.assertNotIn("严重", tlines)
            self.assertIn("75/-/", tlines)
            with self.assertRaises(ValueError):
                f.report(side, records + [records[0]])

    def test_randomized_trace_roundtrips(self):
        rng = random.Random(512)

        def answer(size, worker, d, opts):
            if worker:
                options = [WRITE] * 5 + [REPORT, "{", "{}"]
            else:
                options = [DELEGATE] * 5 + [WRITE, FINAL, '{"tool":"unknown","args":{}}']
                if "json_schema" not in opts:
                    options.append('{"delegate":"unknown","task":"go"}')
            if rng.random() < 0.08:
                return ("{", "length")
            return rng.choice(options)

        for i in range(40, 80):
            task = row(("PF02", "PD01", "TF02", "TD02")[i % 4])
            _run(rng.choice(["D4", "E4"]), answer, i, task)


if __name__ == "__main__":
    unittest.main()
