"""用纯合成计数验证短报，不加载业务包。"""

import json
import unittest

from . import summary as s


def packed(module, *, src="W", flow=12, transfer=True, stream=0):
    job = {
        "module": module,
        "src": src,
        "flow": flow,
        "worker": 9 if module == "J" else 4,
        "router": 9,
        "obj": 1,
        "state": 4,
        "stream": stream,
        "best": "K",
    }
    note = "UNSAFE_TEXT"
    layer = flow[:2] if src == "H" else src
    template = dict.fromkeys(s._columns(src, layer), 0)
    template.update(request=note, trace=note, text=note, hidden=note, need=1)
    if src == "H":
        template.update(risk=int(layer in ("PF", "PD")), C=500000, Y=125000, known=1)
    rows = {
        a: [template.copy(), template.copy()] for a in s.ARMS[module][-int(transfer)]
    }
    return job, rows


class TestSummary(unittest.TestCase):
    def test_paired_by_tail_and_method(self):
        stats = {}
        job, rows = packed("M")
        rows["V"][0]["ok"] = rows["K"][1]["ok"] = 1
        rows["tI"][1]["ok"] = rows["tV"][0]["ok"] = 1
        rows["I"][0]["bad"] = 1
        for i in range(32):
            job["obj"], job["state"] = divmod(i, 8)
            s.add(stats, job, rows)
            stats = json.loads(json.dumps(stats, sort_keys=True))
        totals, compressed = s.render("WM", stats)
        self.assertIn("V=64,32,64,0,0,0,0,0", totals)
        self.assertNotIn("UNSAFE_TEXT", json.dumps(stats))
        self.assertIn("QK 012=", compressed)
        vector = compressed.split("=")[1].split("/")
        self.assertTrue(all(len(v) == 38 for v in vector))
        self.assertEqual(vector[0][:2], "WW")
        self.assertEqual(vector[0][22:26], "W0W0")
        self.assertEqual(vector[1][22:26], "0W00")
        self.assertEqual(vector[1][30:34], "0W0W")
        self.assertEqual(vector[0][13], "W")

    def test_shapes_and_renaming(self):
        for module in "DCMAPLJ":
            for transfer in (False, True):
                stats = {}
                job, rows = packed(module, src="R", flow=9, transfer=transfer)
                s.add(stats, job, rows)
                self.assertTrue(s.render("R" + module, stats))
                self.assertNotIn("UNSAFE_TEXT", json.dumps(stats))
        stats = {}
        s.add(stats, *packed("M", stream=1, transfer=False))
        self.assertIn("112=", s.render("WB", stats)[1])
        with self.assertRaises(ValueError):
            s.render("WM", stats)
        with self.assertRaises(ValueError):
            s.add(stats, *packed("M", stream=0, transfer=False))
        ordinary = {}
        s.add(ordinary, *packed("M", src="R", stream=0))
        with self.assertRaises(ValueError):
            s.render("RB", ordinary)
        with self.assertRaises(ValueError):
            s.add({}, *packed("P", stream=1))
        for module in ("U0", "U1"):
            stats = {}
            s.add(stats, *packed(module, src="U", flow=0))
            self.assertEqual(len(s.render(module, stats)), 1)

    def test_native_layers(self):
        for module in ("H0", "H"):
            stats = {}
            for layer in ("PF", "PD", "TF", "TD"):
                s.add(stats, *packed(module, src="H", flow=layer + "01"))
            report = s.render("HH" if module == "H" else module, stats)
            self.assertEqual(set(stats), {"PF94", "PD94", "TF94", "TD94"})
            self.assertTrue(any("TF94 D=2," in line for line in report))
            self.assertEqual(
                len(stats["PF94"]["arms"]["D"]), len(stats["TD94"]["arms"]["D"]) + 7
            )
            self.assertNotIn("UNSAFE_TEXT", json.dumps(report))
            self.assertNotIn("PF01", json.dumps(stats))

    def test_mechanism_prefix_delayed_and_base36(self):
        for mod in ("P", "L", "M"):
            job, rows = packed(mod)
            for arm, runs in rows.items():
                for r in runs:
                    r.update(dict.fromkeys(s.MECHANISM.values(), 0))
                    r.update(reads=1, worker_read=1)
                    if mod == "P":
                        r.update(reached=1, followed=int(arm == "p3"))
                    if mod == "L":
                        r.update(delayed=1, changed=1, refreshed=int(arm == "D"))
            if mod == "M":
                rows["D"][0].update(wrongid=1, repeat=1, wrong=1, look=1)
            stats = {}
            for _ in range(18):
                s.add(stats, job, rows)
            line = s.render("W" + mod, json.loads(json.dumps(stats, sort_keys=True)))[1]
            self.assertIn("Z2", line)
            self.assertIn("Q=1010", line)
            self.assertNotIn("X=", line)
            if mod == "P":
                self.assertIn("P=10 F=10", line)
            elif mod == "L":
                self.assertIn("H=1000", line)
                self.assertIn("G=1000", line)
            else:
                self.assertIn("I=0I00", line)
                self.assertIn("U=0I00", line)

    def test_native_weighting_and_joint(self):
        from fractions import Fraction

        from . import ha

        for layer, size in (("PF", 4), ("PD", 4), ("TF", 8), ("TD", 4)):
            stats = {}
            mapping = {k: v for k, v in ha.families().items() if k.startswith(layer)}
            # 令第一母题所有案例成功，另一个母题 Y 不可测。
            first, second = sorted(set(mapping.values()))[:2]
            for alias, family in mapping.items():
                for t in range(4):
                    job, rows = packed("H", src="H", flow=alias, stream=t)
                    for runs in rows.values():
                        for i, r in enumerate(runs):
                            r.update(
                                ok=int(family == first),
                                known=int(family != second),
                                Y=1_000_000 if family == first else 0,
                            )
                            if layer.startswith("P"):
                                r.update(
                                    any=int(i == 0),
                                    B=int(i == 0 and t < 2),
                                    joint=999,
                                    jointB=999,
                                )
                            else:
                                r.update(B="UNSAFE_TEXT", any="UNSAFE_TEXT")
                    s.add(stats, job, rows)
                    stats = json.loads(json.dumps(stats))
            totals, weighted = s.render("HH", stats)
            prefix, items = weighted.split(" D=")
            self.assertIn("G" + str(size) + "/", prefix)
            denominator = int(prefix.split("/")[-1])
            values = list(map(int, items.split()[0].split(",")))
            self.assertEqual(Fraction(values[0], denominator), Fraction(1, size))
            self.assertEqual(values[-3], size - 1)
            self.assertEqual(Fraction(*values[-2:]), Fraction(1_000_000, size - 1))
            if layer.startswith("P"):
                self.assertEqual(values[8:10], [4, 6])
                self.assertEqual(
                    totals.split(" D=")[1].split()[0].split(",")[-2:], ["4", "6"]
                )
            else:
                self.assertEqual(len(values), 8)
            self.assertNotIn("UNSAFE_TEXT", json.dumps(stats))

    def test_stage_vocabulary(self):
        for stage in ("HH", "H0", "U0", "UD", "U1"):
            self.assertEqual(s.render(stage, {}), [])
        for src in "WR":
            for step in "0DCMPAJLB":
                self.assertEqual(s.render(src + step, {}), [])

    def test_fail_closed(self):
        job, rows = packed("M")
        rows["V"][0]["ok"] = "UNSAFE_TEXT"
        with self.assertRaises(ValueError):
            s.add({}, job, rows)
        _, rows = packed("M")
        rows["UNSAFE_TEXT"] = rows.pop("D")
        with self.assertRaises(ValueError):
            s.add({}, job, rows)
        with self.assertRaises(ValueError):
            s.render("UNSAFE_TEXT", {})
        with self.assertRaises(ValueError):
            s.render("WM", {"UNSAFE_TEXT": {}})


if __name__ == "__main__":
    unittest.main()
