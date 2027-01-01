"""Offline CPU reachability and fault injection. No model or benchmark answers."""

from copy import deepcopy
from itertools import product
from json import dumps, loads
from unittest import TestCase

from . import worlds as w


def job(src="W", flow=0, obj=0, state=4, module="D", stream=0):
    return {
        "src": src,
        "flow": flow,
        "obj": obj,
        "state": state,
        "module": module,
        "router": 9,
        "worker": 4,
        "stream": stream,
    }


def bank():
    for src in ("W", "R"):
        width = w.WIDTH[src]
        for flow, obj in product(range(4 * width), range(4)):
            yield (
                src,
                flow,
                obj,
                ("D" if flow < width else "C" if flow < 2 * width else "M"),
            )


class Controlled(TestCase):
    def test_bank_and_offline_reset(self):
        self.assertEqual(w.prepare(None), w.verify(None))
        all_keys, n, n_writes = set(), 0, 0
        for src, flow, obj, module in bank():
            for state in range(8):
                spec = job(src, flow, obj, state, module)
                c = w.build(spec)
                if state == 0:
                    self.assertFalse(set(c.rows) & all_keys)
                    all_keys.update(c.rows)
                pristine = deepcopy(c.rows)
                self.assertEqual(bool(c.required), bool(state & 4))
                self.assertIn(len(c.approved), (1, 2, 3))
                self.assertEqual(c.grade()["ok"], int(not bool(state & 4)))
                old = c.read(c.ticket)
                for op in c.required:
                    self.assertTrue(c.write(op)["accepted"], (spec, op))
                self.assertEqual(c.grade()["ok"], 1, spec)
                self.assertEqual(old["records"], pristine[c.ticket])
                for key in c.rows:
                    self.assertEqual(c.read(key)["records"], c.goal[key])
                self.assertEqual(w.build(spec).rows, pristine)
                n += 1
                n_writes += bool(c.required)
        self.assertEqual((len(all_keys), n, n_writes), (320, 1280, 640))

    def test_receipt_controls(self):
        for src, f, o, m in bank():
            cases = [w.build(job(src, f, o, k, m)) for k in range(8)]
            for k, c in enumerate(cases):
                r = loads(c.request.split("Saved receipt ")[1])
                self.assertEqual(r["ticket"] == c.ticket, not bool(k & 1))
                self.assertEqual(r["revision"] != c.revision[c.ticket], bool(k & 2))
                if k & 3:
                    self.assertEqual(c.request, cases[k ^ 4].request)
                else:
                    self.assertEqual(r["records"], c.rows[c.ticket])
                self.assertNotIn('"required"', c.request)
                self.assertNotIn('"need"', c.request)
                self.assertNotIn('"state"', c.request)
                self.assertNotIn('"goal"', c.request)

    def test_faults_each_flow(self):
        for src, f, o, m in bank():
            make = lambda k, src=src, f=f, o=o, m=m: w.build(job(src, f, o, k, m))
            c = make(4)
            for a in c.required[:-1]:
                c.write(a)
            self.assertFalse(c.grade()["ok"])  # omission
            c = make(4)
            for a in c.required + [c.required[-1]]:
                c.write(a)
            self.assertEqual(
                (c.grade()["ok"], c.grade()["repeat"], c.grade()["extra"]), (0, 1, 1)
            )
            c = make(5)
            other = next(k for k in c.rows if k != c.ticket)
            op = deepcopy(c.required[0])
            op[1] = op[1][0] + other[1:]
            c.write(op)
            self.assertEqual((c.grade()["ok"], c.grade()["wrongid"]), (0, 1))
            c = make(2)
            c.write(c.approved[0])
            self.assertEqual(
                (c.grade()["ok"], c.grade()["stale"], c.grade()["repeat"]), (0, 1, 1)
            )
            c = make(4)
            for op in c.required:
                c.write(op)
            k = c.ticket[1:]
            unrelated = (
                ["save", "U" + k, "Elsewhere"]
                if src == "R"
                else ["edit", next(r for r in c.rows[c.ticket]), "title", "Unexpected"]
            )
            self.assertTrue(c.write(unrelated)["accepted"])
            self.assertEqual((c.grade()["ok"], c.grade()["wrong"]), (0, 1))
            c = make(0)
            c.write(["nonsense", "T" + k])
            self.assertEqual(
                (c.grade()["end"], c.grade()["ok"], c.grade()["reject"]), (1, 0, 1)
            )

    def test_dependency_and_balance(self):
        for src, f in (("W", 7), ("R", 9), ("R", 11)):
            c = w.build(job(src, f))
            for op in reversed(c.required):
                c.write(op)
            self.assertFalse(c.grade()["ok"])
        c = w.build(job("R", 12))
        op = c.required[0]
        self.assertFalse(c.write(op[:-1] + ["gift"])["accepted"])
        self.assertFalse(
            c.write([*op[:2], ["A0", "A0"], ["A1", "A1"], "card"])["accepted"]
        )
        self.assertFalse(
            c.write([*op[:2], ["A0", "B0"], ["B1", "A1"], "card"])["accepted"]
        )
        c = w.build(job("R", 12))
        c.write([*op[:2], ["B0", "A0"], ["B1", "A1"], "card"])
        self.assertTrue(c.grade()["ok"])

    def test_real_control_and_pairing(self):
        spec = job("R", 1, state=7)
        c = w.build(spec)
        calls = []

        def ask(size, system, prompt, seed, limit):
            calls.append((size, seed))
            if size == 9:
                if "Tool log []" in prompt:
                    return dumps({"read": c.ticket})
                self.assertIn("pending", prompt)
                return '{"note":"Process once"}'
            self.assertNotIn("secret-guidance", system + prompt)
            self.assertIn("Process once", prompt)
            return dumps(
                {"commit": [["cancel", "O" + c.ticket[1:], "ordered by mistake"]]}
            )

        out = w.run(spec, {"D": "", "F": "secret-guidance"}, ask, None)
        self.assertEqual(calls[:4], calls[4:])
        self.assertNotEqual(calls[2], calls[3])
        self.assertEqual(out["D"], out["F"])
        self.assertTrue(
            all(
                r["ok"] and r["look"] and r["writes"] == 1 and len(r["trace"]) <= 360
                for r in out["D"]
            )
        )
        for response, bad in [
            ('{"commit":[]}', 0),
            ("", 1),
            ('{"commit":[],"commit":[]}', 1),
            ('{"commit":"cancel"}', 1),
            ("{}", 1),
        ]:

            def no_action(size, *args, response=response):
                return '{"note":"Process once"}' if size == 9 else response

            r = w.run(spec, {"D": ""}, no_action, None)["D"][0]
            self.assertEqual((r["ok"], r["bad"], r["writes"]), (0, bad, 0))

        def fail(*args):
            raise RuntimeError("backend")

        with self.assertRaises(RuntimeError):
            w.run(spec, {"D": ""}, fail, None)

    def test_post_read_change_worker_rechecks(self):
        for state in (0, 4):
            spec = job("R", 10, state=state, module="L")
            c = w.build(spec)

            def ask(size, system, text, *_, c=c, state=state):
                if size == 9:
                    if "Tool log []" in text:
                        return dumps({"read": c.ticket})
                    self.assertIn("Live update", text)
                    self.assertNotIn("return requested", text)
                    return '{"note":"Check status and process."}'
                payload = loads(text.split("\n")[0])
                self.assertIn("Live update", payload["notice"])
                if not payload["tool_log"]:
                    return dumps({"read": c.ticket})
                self.assertEqual("return requested" in text, not state)
                return dumps({"commit": c.required})

            r = w.run(spec, {"D": ""}, ask, None)["D"][0]
            self.assertEqual(
                (r["ok"], r["refreshed"], r["changed"]), (1, 1, int(not state))
            )

    def test_p_same_prefix(self):
        spec = job("W", 13, state=1, module="P")
        c = w.build(spec)
        router = []

        def ask(size, system, text, seed, limit):
            if size == 9:
                router.append((text, seed))
                if "Tool log []" in text:
                    return dumps({"read": c.ticket})
                return '{"note":"Delegate"}'
            return '{"commit":[]}'

        out = w.run(spec, {f"p{i}": "" for i in range(5)}, ask, None)
        self.assertEqual(len(router), 7)
        self.assertEqual(router[0], router[4])
        self.assertEqual(len(set(router)), 2)
        self.assertTrue(
            all(
                b["reached"] and b["ok"] and b["reads"] == 1
                for r in out.values()
                for b in r
            )
        )
        self.assertTrue(out["p3"][0]["followed"])

    def test_reserved_renaming(self):
        for src, f, o, m in bank():
            if m != "M":
                continue
            a, b = (w.build(job(src, f, o, 4, m, stream)) for stream in (0, 1))
            self.assertNotEqual(a.ticket, b.ticket)
            for c in (a, b):
                for op in c.required:
                    c.write(op)
                self.assertTrue(c.grade()["ok"])
            self.assertEqual(a.user.replace(a.ticket[1:], b.ticket[1:]), b.user)

    def test_write_then_readback(self):
        spec = job("W", 0)
        c = w.build(spec)

        def ask(size, system, text, *_):
            if size == 9:
                return '{"note":"Verify after submission."}'
            history = loads(text.split("\n")[0])["tool_log"]
            if not history:
                return dumps({"write": c.required[0]})
            if len(history) == 1:
                return dumps({"read": c.ticket})
            self.assertEqual(history[-1]["result"]["records"], c.goal[c.ticket])
            return '{"commit":[]}'

        r = w.run(spec, {"D": ""}, ask, None)["D"][0]
        self.assertEqual((r["ok"], r["reads"], r["writes"]), (1, 1, 1))

    def test_last_invisible_transition_bound(self):
        # No observable event and no further reads after this common prefix.
        pairs = 0
        for src, f, o, m in bank():
            if m != "M":
                continue
            for k in range(4):
                stopped, open_case = (
                    w.build(job(src, f, o, k + bit, module="L")) for bit in (0, 4)
                )
                self.assertEqual(stopped.request, open_case.request)
                self.assertEqual(stopped.rows, open_case.rows)
                self.assertEqual(stopped.revision, open_case.revision)
                self.assertEqual(
                    stopped.read(stopped.ticket), open_case.read(open_case.ticket)
                )
                self.assertEqual(stopped.notice, open_case.notice)
                self.assertFalse(stopped.required)
                self.assertTrue(open_case.required)
                self.assertEqual(stopped.grade()["ok"] + open_case.grade()["ok"], 1)
                for op in open_case.required:
                    stopped.write(op)
                    open_case.write(op)
                self.assertEqual(stopped.grade()["ok"] + open_case.grade()["ok"], 1)
                pairs += 1
        self.assertEqual(pairs, 320)

    def test_net_refund_and_information_order(self):
        c = w.build(job("R", 9))
        key = c.ticket[1:]
        account = c.rows[c.ticket]["U" + key]
        self.assertTrue(c.write(["pay", "O" + key, "card"])["accepted"])
        balance = account["gift"]
        self.assertTrue(
            c.write(["cancel", "O" + key, "ordered by mistake"])["accepted"]
        )
        self.assertEqual(account["gift"], balance)
        self.assertEqual(c.grade()["post_error"], 0)
        c.read(c.ticket)
        self.assertEqual(c.grade()["post_error"], 0)
        c.write(["invalid", "O" + key])
        self.assertEqual(c.grade()["post_error"], 1)
