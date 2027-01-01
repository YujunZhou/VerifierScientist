"""G10 登记、分母、开发期路线选择。测试不需要业务包、模型和 GPU。"""

import unittest
from collections import Counter

from . import plan as p


def panel(src="R", team=9):
    out = []
    for mod in ("D", "C"):
        for j in p.band(src, mod, teams=(team,)):
            needs_write = int(j["state"] >= 4)
            rows = {}
            for arm in p.BASE + ("A" if mod == "C" else ""):
                ok = int(arm == "K" and j["state"] % 4 == 0)
                rows[arm] = [
                    {
                        "ok": ok,
                        "need": needs_write,
                        "done": ok * needs_write,
                        "wrong": 0,
                        "extra": 0,
                        "bad": 0,
                        "look": 0,
                        "post_error": 0,
                    }
                    for _ in range(2)
                ]
            out.append(
                {
                    "source": src,
                    "team": team,
                    "flow": j["flow"],
                    "obj": j["obj"],
                    "state": j["state"],
                    "rows": rows,
                }
            )
    return out


def rescue(records, flows, tail, arm="F"):
    for r in records:
        if r["flow"] in flows and r["state"] == 5 and r["obj"] == 0:
            r["rows"][arm][tail].update(ok=1, done=1)


class PlanTest(unittest.TestCase):
    def test_initial(self):
        groups = p.initial()
        self.assertEqual(
            {k: len(v) for k, v in groups.items()},
            {"WD": 384, "RD": 256, "H0": 32, "U0": 384},
        )
        self.assertEqual(p.METHODS, "AVWXCI")
        self.assertEqual(set(p.ARMS), set("DFRKNP"))
        self.assertEqual(p.ARMS["D"], "")
        self.assertEqual(len(set(p.ARMS.values())), 6)
        self.assertTrue(all(v.isascii() for v in p.ARMS.values()))
        self.assertEqual(
            p.job("W", "J", 12, 4),
            {
                "src": "W",
                "module": "J",
                "flow": 12,
                "router": 4,
                "worker": 9,
                "obj": 0,
                "state": 0,
                "stream": 0,
            },
        )
        self.assertEqual(
            Counter(j["flow"][:2] for j in groups["H0"]),
            {"PF": 8, "PD": 8, "TF": 8, "TD": 8},
        )
        self.assertEqual(p.extension("U"), [dict(j, module="U1") for j in groups["U0"]])
        self.assertEqual(len({tuple(j.items()) for j in groups["U0"]}), 384)
        with self.assertRaises(ValueError):
            p.extension("R")

    def test_h_paired_roots(self):
        pilot = p.initial()["H0"]
        main = p.extension("H")
        self.assertEqual(len(main), 320)
        seen = set()
        for j in pilot + main:
            self.assertEqual(j["worker"], 4)
            self.assertEqual(j["obj"], j["state"])
            root = j["flow"], j["router"], j["stream"]
            self.assertNotIn(root, seen)
            seen.add(root)
        for task in p.ha.families():
            start = int(task.startswith("P") or int(task[2:]) <= 4)
            for team in p.TEAMS:
                streams = {
                    j["stream"]
                    for j in main
                    if j["flow"] == task and j["router"] == team
                }
                self.assertEqual(streams, set(range(start, start + 4)))

    def test_disjoint_bands_and_slim(self):
        for src, width in p.WIDTH.items():
            all_flows = set()
            for mod, n in (("D", width), ("C", width), ("M", 2 * width)):
                jobs = p.band(src, mod)
                self.assertEqual(len(jobs), n * 4 * 8 * 2)
                self.assertEqual(len({tuple(j.items()) for j in jobs}), len(jobs))
                band = {j["flow"] for j in jobs}
                self.assertFalse(all_flows & band)
                all_flows |= band
                self.assertTrue(
                    all(j["worker"] == 4 and j["stream"] == 0 for j in jobs)
                )
            self.assertEqual(all_flows, set(range(width * 4)))
            for mod in ("P", "L", "A", "J"):
                jobs = p.band(src, mod, teams=[4])
                self.assertEqual({j["flow"] for j in jobs}, band)
                self.assertTrue(
                    all(
                        j["router"] == 4 and j["worker"] == (9 if mod == "J" else 4)
                        for j in jobs
                    )
                )
            repeated = p.band(src, "M", slim=(9,), repeat=1)
            self.assertEqual(
                Counter(j["router"] for j in repeated),
                {9: 2 * width * 8 * 2, 4: 2 * width * 8 * 4},
            )
            self.assertTrue(
                all(
                    j["stream"] == 1 and (j["router"] == 4 or j["obj"] < 2)
                    for j in repeated
                )
            )

    def test_gate_overlap_and_misuse(self):
        for src, team in (("W", 9), ("R", 4)):
            records = panel(src, team)
            expected = {"best": "K", "route": "limited", "flows": 0, "misused": 0}
            self.assertEqual(p.gate(records), expected)
            rescue(records, (0, 1), 0)
            rescue(records, (1, 2), 1)
            self.assertEqual(p.gate(records), dict(expected, flows=1))
            rescue(records, (p.WIDTH[src],), 0, "A")
            rescue(records, (p.WIDTH[src],), 1, "A")
            rows = records[0]["rows"]
            rows["R"][0].update(look=1, post_error=1, wrong=1, extra=1)
            rows["R"][1].update(look=1, post_error=1, extra=1)
            rows["F"][0].update(wrong=1)
            self.assertEqual(
                p.gate(records[::-1]), dict(expected, flows=2, route="full", misused=2)
            )

    def test_unknown_never_creates_signal(self):
        records = panel()
        for tail in range(2):
            rescue(records, (0, 1), tail)
        self.assertEqual(p.gate(records)["route"], "full")
        records[5]["rows"]["K"][1]["bad"] = 1
        self.assertEqual(p.gate(records)["route"], "limited")
        for r in records:
            for tails in r["rows"].values():
                if tails[1]["need"]:
                    tails[1]["bad"] = 1
        self.assertEqual(p.gate(records)["route"], "reach")
        for r in records:
            for tails in r["rows"].values():
                for m in tails:
                    m["bad"] = 1
        self.assertEqual(
            p.gate(records), {"best": "D", "route": "reach", "flows": 0, "misused": 0}
        )

    def test_gate_isolation(self):
        rows = panel()
        for bad in ([], rows[1:], rows[1:] + rows[1:2]):
            with self.assertRaises(ValueError):
                p.gate(bad)
        for bad in (
            {"source": "W"},
            {"team": 4},
            {"flow": 8},
            {"state": True},
            {"rows": {}},
            {"obj": 4},
        ):
            with self.assertRaises(ValueError):
                p.gate([dict(rows[0], **bad)] + rows[1:])
        rows[0]["rows"]["K"][0]["need"] = 1
        with self.assertRaises(ValueError):
            p.gate(rows)


if __name__ == "__main__":
    unittest.main()
