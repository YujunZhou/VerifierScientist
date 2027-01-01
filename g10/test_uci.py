from itertools import product
from unittest import TestCase

from . import uci


class UCI(TestCase):
    def test_full(self):
        for f, b, k in product(range(8), range(6), range(4)):
            job = {"flow": f, "obj": b, "state": k, "stream": 0, "router": 9}

            def answer(size, sys, text, *a, b=b, f=f):
                if size == 9:
                    if "Official lookup" not in text:
                        return '{"lookup":true}'
                    self.assertIn(uci.METRICS[f], text)
                    return '{"note":"do it"}'
                return uci.dump({"partition": b + 1, "function": uci.KEYS[f]})

            self.assertTrue(
                all(x["ok"] and x["look"] for x in uci.episode(job, "", answer))
            )

    def test_malformed_and_wrong(self):
        job = {"flow": 0, "obj": 0, "state": 1, "stream": 0, "router": 9}
        for text in [
            "{}",
            '{"partition":true,"function":"bills"}',
            '{"partition":1,"function":"units"}',
            '{"partition":2,"function":"bills"}',
        ]:

            def answer(size, *args, text=text):
                return '{"note":"do it"}' if size == 9 else text

            self.assertFalse(any(x["ok"] for x in uci.episode(job, "", answer)))

    def test_malformed_router(self):
        job = {"flow": 0, "obj": 0, "state": 1, "stream": 0, "router": 9}
        for text in ['{"note":NaN}', '{"note":Infinity}', r'{"note":"\ud800"}']:

            def answer(size, *args, text=text):
                self.assertEqual(size, 9)
                return text

            self.assertTrue(all(x["bad"] for x in uci.episode(job, "", answer)))
