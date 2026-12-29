"""CPU only. Synthetic accounting tests and one scripted no-action check on the allowed P panel."""

import itertools
import json
import unittest
from unittest.mock import patch

import forecast6 as fc
import native6 as n
import receipt6 as rc
import study6
import test_forecast6 as tf
import test_native6 as tn


class Receipt(unittest.TestCase):
    def test_all_states_and_margins(self):
        values = []
        for code, b in itertools.product(range(6), (0, 1)):
            e = dict(rx=code, met=int(code != rc.REPLAY), B=b, writes=1)
            rc.validate_end(e, "PF02")
            m = rc.mark(e)
            rc.validate_counts(m, 1, b)
            self.assertEqual(rc.state(e), "n" if b or code in (1, 2) else ("y" if code == 0 else "u"))
            self.assertEqual(m["cap"], 1 - b)
            values.append(e)
        for a, b in itertools.product(values, repeat=2):
            pair = rc.joint([(a, b)])
            rc.validate_joint(pair, rc.mark(a), rc.mark(b), 1)
            self.assertEqual(pair[rc.state(a) + rc.state(b)], 1)
        for x in (dict(rx=True, met=1), dict(rx=7, met=1), dict(rx=0, met=0), dict(rx=rc.REPLAY, met=1)):
            with self.assertRaises(ValueError):
                rc.validate_end(dict(x, writes=1), "PD02")
        self.assertEqual(rc.mark(dict(rx=rc.UNKNOWN, met=0, B=0))["cap"], 0)

    def test_native_supplement_preserves_actions_and_outputs(self):
        original = tn.Script().run()
        with patch.object(rc.guard, "judge", return_value=(1, "pass")) as guard:
            d = tn.Script().run()
        self.assertEqual(guard.call_count, 8)
        self.assertEqual(n.summary([d]), n.summary([original]))
        self.assertEqual(n.brief([d]), n.brief([original]))
        self.assertEqual(n.contrasts([d]), n.contrasts([original]))
        self.assertEqual(n.accept([d])["open_vs_fixed_yy"], 2)
        self.assertEqual(n.accept([d])["fixed_sy"], 2)
        self.assertEqual(n.accept([d])["fixed_cap"], 2)
        study6.numeric(n.accept([d]), 80)
        with self.assertRaises(ValueError):
            n.validate(dict(d, raw_0_rx=-1), tn.JOB)
        with self.assertRaises(ValueError):
            n.validate(dict(d, raw_0_met=0), tn.JOB)

    def test_errors_are_visible_and_not_accepted(self):
        with patch.object(rc.guard, "judge", side_effect=ValueError("sensitive input")):
            d = tn.Script().run()
        m = n.accept([d])
        self.assertEqual((m["raw_parse"], m["raw_du"], m["raw_sy"], m["raw_su"]), (2, 2, 0, 2))
        self.assertNotIn("sensitive", json.dumps([d, m]))

        def changed(alias, s):
            s._bank.conn.execute("insert into ledger values(8)")
            return 1, "pass"

        with patch.object(rc.guard, "judge", side_effect=changed):
            d = tn.Script().run()
        m = n.accept([d])
        self.assertEqual((m["raw_replay"], m["raw_sy"], m["raw_su"], m["raw_cap"]), (2, 0, 2, 2))

    def test_policy_weighting_and_wrong_pairs(self):
        with patch.object(rc.guard, "judge", return_value=(1, "pass")):
            _, d, _ = tf.fork([1] * 4, [0] * 4, alias="PF01")
        m = fc.accept([d, d])
        study6.numeric(m, 80)
        self.assertEqual((m["coin_sy"], m["static_sy"], m["ab_ny"]), (0.5, 1, 1))
        self.assertEqual((m["coin_dy"], m["coin_du"], m["static_cap"]), (1, 0, 1))
        self.assertEqual(fc.accept([dict(d, vote_ab=3, vote_ba=3)])["static_sy"], 0.5)
        for bad in (dict(r0_ny=0), dict(r0_ny=0, r0_yn=2), dict(a0_sy=1), dict(a0_parse=1)):
            with self.assertRaises(ValueError):
                fc.validate({**d, **bad}, ("A4", "PF01", 1, "screen"))

    def test_render(self):
        s = study6.Study("native", 10, 10)
        lines = []
        study6.render(lines, "ACCEPT", {"A4_PF": [tn.Script().run()]}, s.module.accept, 80)
        self.assertEqual(len(lines), 2)
        self.assertEqual(len(lines[0].split()) + 1, len(lines[1].split()))
        self.assertTrue(lines[0].startswith("ACCEPT_KEY "))
        self.assertTrue(lines[1].startswith("ACCEPT A4_PF "))
        for v in lines[1].split()[2:]:
            int(v)


class SandboxReceipt(unittest.TestCase):
    def test_real_train_r_p_scripted_no_action(self):
        """Exercise every allowed P runtime before dispatch. No data, prompts or traces printed."""
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        import acquire44
        import dispatch6 as d
        import prefix_probe as pp

        def generate(messages, **opts):
            props = (opts.get("json_schema") or {}).get("properties", {})
            response = (
                {"finding": "test", "recommendation": "test"} if "finding" in props else {"final": "test"}
            )
            return dict(
                text=json.dumps(response), prompt_ids=[1, 2], generated_ids=[4], finish_reason="eos"
            )

        def one(alias):
            meters = {size: acquire44.Synthetic(SimpleNamespace(generate=generate)) for size in "49"}
            job = ("A4", alias, 0, "screen")
            result = study.execute(v, meters, rows, job)
            study.module.validate(result, job)
            summary = study.module.accept([result])
            study6.numeric(summary, 80)
            self.assertTrue(
                all(not x for k, x in summary.items() if k.endswith(("_parse", "_replay", "_dy", "_sy")))
            )
            self.assertEqual(
                summary["raw_cap" if track == "native" else "coin_cap"],
                (2 if track == "native" else 1) if alias == "PF01" else 0,
            )
            return summary["n"]

        for track in ("native", "forecast"):
            study = study6.Study(track, 10, 10)
            _, v, rows, _ = study.inventory("screen")
            self.assertEqual(set(rows), set(rc.guard.MINIMUM))
            v.join_key = bytes(32)
            with TemporaryDirectory() as tmp, d.installed(study), pp.quiet():
                d.project_subset(v, d.run.REPO, rows, Path(tmp))
                with ThreadPoolExecutor(max_workers=8) as pool:
                    counts = list(pool.map(one, sorted(rows)))
            self.assertEqual(counts, [2 if track == "native" else 1] * 8)
