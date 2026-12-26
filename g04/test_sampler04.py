import hashlib
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import sampler04 as s


class Guard(unittest.TestCase):
    def test_temporary_only(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "base"
            site = Path(d) / "node"
            site.mkdir()
            p = root / "srt/layers/sampler.py"
            p.parent.mkdir(parents=True)
            p.write_text(s.TARGET)
            (root / "__init__.py").touch()
            with self.assertRaises(ValueError):
                s.service_path(site, root)
            with patch.object(s, "PIN", hashlib.sha256(p.read_bytes()).hexdigest()):
                s.service_path(site, root)
            self.assertEqual(p.read_text(), s.TARGET)
            self.assertEqual((site / "sglang/srt/layers/sampler.py").read_text(), s.LIMITED)
            self.assertTrue((site / "sglang/__init__.py").samefile(root / "__init__.py"))

    def test_endpoints(self):
        k = 2**32 - 1
        top = 1 - 2.0**-32
        self.assertLessEqual((k - 1) / k, top)
        for n in [0, 1, 20, k // 2, k - 1]:
            self.assertEqual(n / k, min(n / k, top))
        self.assertEqual(-math.log(-math.log(top)) - math.inf, -math.inf)
