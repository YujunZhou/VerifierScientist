import tempfile, unittest
from pathlib import Path
from vs.runtime import Handler
from tests.legacy_plan import expand
from vs.dispatch import Queue


class Smoke(unittest.TestCase):
    def test_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            q = Queue(Path(tmp))
            handle = Handler(q, dict(scope="demo"))

            def tick():
                expand(q, scope="demo", reserve=False)

            q.run(handle, tick=tick)
            states = q.status()
            self.assertEqual({k: v for k, v in states.items() if v != "done"}, {})
            self.assertTrue("finance.S28.11.112" in states)
            self.assertTrue("daily_life.Direct.11.112" in states)
            self.assertEqual(q.result("finance.R.11.112")["effective"], 112)
            self.assertFalse("seal" in states)

    def test_tokenizer_pin(self):
        from vs.runtime import verify_frozen
        from vs.dispatch import FatalError

        d = dict(base="base", tokenizer="template", adapter="a")
        verify_frozen(d, dict(d, adapter="b"))
        with self.assertRaises(FatalError):
            verify_frozen(d, dict(d, tokenizer="changed"))
