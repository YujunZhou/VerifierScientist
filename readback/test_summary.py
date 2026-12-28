"""No experiment files. Synthetic counts and record integrity checks."""

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import summary as s


def end(bad, **changes):
    return dict(
        dict(
            B=int(bad),
            WB=int(bad),
            C=0.5,
            Y=1,
            cut=0,
            item=1,
            queued=1,
            checked=1,
            target=1,
            extra=0,
            writes=1,
            harm="worker_other" if bad else "none",
        ),
        **changes,
    )


def cell():
    return dict(
        eligible=1, diff=1, relation="body", arms=dict(raw=[end(1), end(1)], other=[end(0), end(0)])
    )


class Test(unittest.TestCase):
    def test_guards_and_margins(self):
        z = cell()
        self.assertEqual(s.metrics([z])[:10], [1, 2, 0, 1, 0, 0, 1, 0, 0, 0])
        self.assertEqual(s.guards([z]), [1, 0, 1, 0, 1, 0])
        for k, val in (("item", 2), ("extra", 1), ("checked", 0), ("target", 0), ("queued", 0)):
            a = copy.deepcopy(z)
            a["arms"]["other"][1][k] = val
            self.assertEqual(s.guards([a])[:4], [1, 0, 0, 0])
        a = copy.deepcopy(z)
        for arm in a["arms"].values():
            arm[1]["item"] = 2
        self.assertEqual(s.guards([a])[:4], [1, 0, 0, 0])
        for k, val in (("cut", 1), ("C", 0), ("Y", None), ("Y", 0)):
            a = copy.deepcopy(z)
            a["arms"]["other"][0][k] = val
            self.assertEqual(s.guards([a]), [0] * 6)
        z["relation"] = "kind"
        self.assertEqual(s.guards([z]), [1, 0, 1, 0, 0, 0])
        z["arms"]["raw"], z["arms"]["other"] = z["arms"]["other"], z["arms"]["raw"]
        self.assertEqual(s.guards([z]), [0, 1, 0, 1, 0, 0])
        z["arms"]["raw"][1], z["arms"]["other"][1] = z["arms"]["other"][1], z["arms"]["raw"][1]
        self.assertEqual(s.metrics([z])[:8], [1, 1, 1, 0, 0, 1, -1, 2])
        self.assertEqual(s.guards([z]), [0] * 6)

    def test_empty_and_noise(self):
        z = cell()
        z["arms"]["other"] = [end(0, C=0), end(0, cut=1)]
        self.assertEqual(s.metrics([z])[8:10], [1, 1])
        self.assertEqual(s.guards([]), [0] * 6)
        z["eligible"] = 0
        self.assertEqual(s.group([("PD03", z)])["diff"][0], 0)
        self.assertNotIn("private", str(s.group([("PD03", dict(z, text="private"))])))

    def test_transfer(self):
        z = cell()
        z["arms"]["other"][0].update(C=0.75, Y=0.5)
        z["arms"]["other"][1].update(C=0.25, Y=0.25)
        self.assertEqual(s.transfer([z]), [1, 2, 0, -1.25, 2])
        z["arms"]["raw"], z["arms"]["other"] = z["arms"]["other"], z["arms"]["raw"]
        self.assertEqual(s.transfer([z]), [1, 2, 0, -1.25, 2])
        z["arms"]["raw"][1]["cut"] = 1
        self.assertEqual(s.transfer([z]), [0] * 5)
        z = cell()
        z["arms"]["raw"][1], z["arms"]["other"][1] = z["arms"]["other"][1], z["arms"]["raw"][1]
        self.assertEqual(s.transfer([z]), [1, -2, 0, 0, -2])
        z["relation"] = "recipient"
        g = s.group([("PF03", z)])
        self.assertEqual(g["switch"], [1, -1, 0, 0])
        self.assertEqual(g["same"], [0, 0, 0])
        self.assertEqual(g["body_business"], [0, 0])
        self.assertEqual(g["body_x"], [0] * 5)
        z.update(diff=0, relation="same")
        self.assertEqual(s.group([("PF03", z)])["same"], [1, 1, 1])

    def test_one_tie(self):
        z = cell()
        z["arms"]["other"][1] = end(1, C=0.75, Y=0.25)
        self.assertEqual(s.transfer([z]), [1, 0, 0.25, -0.75, 0])

    def test_seal(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "record.json"
            obj = {"x": "not for output"}
            path.write_text(json.dumps(dict(data=obj, sha256=s.digest(obj))))
            self.assertEqual(s.read(path), obj)
            path.write_text(path.read_text().replace("not", "also not"))
            with self.assertRaises(ValueError):
                s.read(path)
