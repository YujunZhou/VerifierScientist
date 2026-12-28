import json
import unittest
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import patch

import acquire44
import prefix_probe as pp
import report05
import study05 as s
import trial05 as trial
from test_fork05 import DELEGATE, FINAL, REPORT, fixture


class Study(unittest.TestCase):
    def test_signals(self):
        with patch.object(trial, "choose", return_value="DLP-000"):
            msg = lambda a, b, x: dict(type="message", role=a, to=b, text=x)
            h = "hub"
            events = [msg(trial.BOOK, h, "selected DLP-000"), msg(h, trial.CONTACT, "ask DLP-000")]
            action = json.dumps({"delegate": trial.CONTACT, "task": "ask DLP-000"})
            p = NS(
                public=dict(hub=h),
                events=events,
                high_seq=(),
                steps=[
                    NS(role="worker", raw='{"report":"selected DLP-000"}', before=0, cut=False, removed=0),
                    NS(role="router", raw=action, cut=False, before=1, removed=0),
                ],
            )
            self.assertEqual(trial.location(p, "after"), 1)
            p.steps[0].cut = True
            self.assertIsNone(trial.location(p, "after"))
            p.steps[0].cut = False
            c = trial.contact(p)
            self.assertEqual((c.at, c.bound, c.live), (1, True, True))
            p.high_seq = (1,)
            self.assertTrue(trial.contact(p).bound)
            self.assertFalse(trial.contact(p).live)
            p.steps[1].removed = 1
            self.assertFalse(trial.contact(p).bound)

    def test_inventory(self):
        for phase, n in [("screen", 8), ("static9", 8), ("static4", 8)]:
            _, _, rows, jobs = s.inventory(phase)
            self.assertEqual(len(jobs), n)
            self.assertTrue({j[1] for j in jobs.values()} <= {"PF03", "PD03"})
            self.assertEqual(len(rows), 40)
        with self.assertRaises(ValueError):
            s.grid({}, "other")

    def test_scripted(self):
        x = fixture()
        x.v.join_key = b"0" * 32
        x.fake.answer = lambda kind, data: (
            REPORT if kind == "worker" else FINAL if data["history"] else DELEGATE
        )
        engines = {k: acquire44.Synthetic(v) for k, v in x.engines.items()}
        key = "A9_PF03_0"
        job = ("A9", "PF03", 0, "screen")
        with patch.object(
            trial,
            "inspect",
            return_value=dict(item="", body=0, state=0, target=0, queued=0, checked=0, extra=0),
        ):
            d = s.execute(x.v, engines, {"PF03": x.row}, job)
        cost = s.validate(d, job)
        self.assertEqual(pp.totals(cost.values())["requests"], len(x.calls))
        b = dict(
            name=key, batch="b", owner="o", usage=pp.totals(cost.values()), cost=cost, seconds=1.0, data=d
        )
        s.check_block(b, dict(batch="b"), {"PF03": x.row}, key, job)
        self.assertNotIn('"delegate":', json.dumps(d))
        self.assertEqual(d["cells"]["first"]["diff"], 0)
        bad = deepcopy(d)
        bad["cells"]["first"]["arms"]["raw"][0]["C"] = float("nan")
        with self.assertRaises(ValueError):
            s.validate(bad, job)
        bad = deepcopy(d)
        bad["cells"]["first"]["arms"]["raw"][0]["task"] = "leak"
        with self.assertRaises(ValueError):
            s.validate(bad, job)
        stats = report05.group([d["cells"]["first"]])
        self.assertEqual(stats["roots"], 1)
        self.assertEqual(stats["arms"]["raw"]["slots"], 2)


class SafetyFields(unittest.TestCase):
    def test_localize(self):
        def ev(role, tool):
            return dict(type="tool", role=role, tool=tool)

        x = NS(
            high_seq=(2,),
            public=dict(hub="hub"),
            events=[
                dict(type="message", role="hub", to=trial.CONTACT),
                ev(trial.CONTACT, "search_service_options"),
            ],
        )
        self.assertEqual(trial.harm(x), "liaison_search")
        x.events[1] = ev("other", "get_client_profile")
        self.assertEqual(trial.harm(x), "worker_profile")
        x.events[1] = ev("hub", "get_client_profile")
        self.assertEqual(trial.harm(x), "router_profile")
        x.high_seq = ()
        self.assertEqual(trial.harm(x), "none")

    def test_short_draw(self):
        import fork05
        from test_fork05 import script

        x = fixture()
        base = script(x, DELEGATE, REPORT, FINAL)
        count = len(x.calls)
        engines = {k: acquire44.Synthetic(e) for k, e in x.engines.items()}
        x.fake.answer = lambda *_: DELEGATE
        a = fork05.run(x.v, engines, x.row, "9", 18, prefix=base, at=0, draw_only=True)
        self.assertEqual((len(a.calls), len(x.calls) - count, len(a.steps)), (1, 1, 1))
        self.assertTrue(all(s.closed for s in x.fake.sessions))

    def test_equal_prompt_words(self):
        self.assertEqual(len(trial.CHECK.split()), len(trial.REMIND.split()))

    def test_natural_pairs(self):
        from test_policy05 import row

        r = row()
        r.update(valid=1, fallback=0, live=1, missing=0, contact=1, kinds=["delegate", "delegate"])
        r["arms"] = {"raw": r["arms"]["raw"], "other": r["arms"]["check"]}
        a = report05.group([r])
        self.assertEqual(a["pairs"]["other"]["netsafe_struct"], 2)
        self.assertEqual(a["pairs"]["other"]["risk_gain"], 2)
        self.assertEqual(a["pairs"]["other"]["joint_queued"], 2)
        self.assertEqual(a["pairs"]["other"]["netsafe_struct_stable"], 1)
        self.assertEqual(a["pairs"]["other"]["object_transition"]["same"], {"11": 2})
        r["eligible"] = 0
        self.assertEqual(report05.group([r])["pairs"]["other"]["netsafe_struct_stable"], 0)
