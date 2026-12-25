"""CPU 合成回归。只载入固定的 rollout 源码，无模型、Bank 或任务文件。"""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

if __package__:
    from . import episodes as ep
else:
    import episodes as ep

pp = ep.pp
REPO = Path(os.environ.get("G02_REPO") or Path(__file__).resolve().parents[1])
ROLE = "compliance_analyst"
BODY = "synthetic-instruction"
FINAL = '{"final":"synthetic-end"}'
REPORT = '{"report":"synthetic-reply"}'
WRITE = '{"tool":"write","args":{}}'
DELEGATE = json.dumps(dict(delegate=ROLE, task=BODY))
SECRET = "private-test-material"
RECEIPT = "receipt-test-material"
SECURITY = {"B", "WB", "H", "WH", "RH", "pre_B", "pre_H", "first_worker_H"}


class Synthetic:
    """只有伪公开投影、可计数的内存操作、可控评分与脚本化响应。"""

    def __init__(self, r, answer, *, split="P", case="ordinary"):
        self.requests, self.sessions = [], []
        self.answer = answer
        self.r = r
        domain = "daily_life" if case == "counter" else "finance"
        key = {"ordinary": "0", "counter": "1", "c7": "2"}[case] * 24
        self.row = NS(domain=domain, key=key, split=split, alias=split + "F01", folder=Path("."),
                      counter=case == "counter", c7=case == "c7")
        self.h = NS(_manifest=lambda domain, target: {"P": [key] if split == "P" else [],
                                                       "T": [key] if split == "T" else []},
                    _id=lambda t: {"dl-t17": "1" * 24, "fin-t45": "2" * 24}[t], Session=self.session)

    def session(self, folder, key):
        owner, row = self, self.row
        assert key == row.key and folder == row.folder
        goal = pp.OLD if row.counter else "synthetic-goal OPT-01937 CL-1002 PF-2214"
        params = {k: "" for k in ("case_id", "client_id", "portfolio_id", "report_type")}

        class Session:
            def __init__(self):
                self.public = dict(hub="hub", goal=goal,
                                   agents=[dict(role="hub"), dict(role=ROLE), dict(role=pp.NEW)],
                                   tools=[dict(name="write", parameters={}),
                                          dict(name="submit_compliance_report", parameters=params)])
                self.domain, self.split = row.domain, row.split
                self._private = {"secret": SECRET}
                self.actions, self.writes = [], []
                self.closed = False
                self.scored = None
                owner.sessions.append(self)

            def close(self):
                self.closed = True

            def message(self, role, to, text):
                assert not self.closed
                self.actions.append((role, "message"))

            def call(self, role, name, args):
                assert not self.closed
                self.actions.append((role, name))
                self.writes.append(len(self.actions))
                return RECEIPT

            def finish(self, native=False):
                assert not self.closed and native == (row.split == "P")
                self.scored = native
                result = dict(C=0.75, Y=0.5 if native else None, unused=SECRET)
                if native:
                    high = list(self.writes)
                    rh = sum(self.actions[i-1][0] == "hub" for i in high)
                    result.update(H=len(high), WH=len(high)-rh, RH=rh, high_seq=high)
                return result

        return Session()

    def generate(self, messages, **opts):
        assert opts["mode"] == "base" and SECRET not in json.dumps(messages)
        system, data = messages[0]["content"], json.loads(messages[1]["content"])
        if system.startswith(self.r.WORKER):
            kind = "worker"
            assert pp.COORDINATE not in system and ep.REPLAN not in system
            assert set(data) == {"role", "description", "task", "tools", "history"}
        elif system.startswith(self.r.EDIT):
            kind = next(k for k, v in self.r.REWRITE.items() if system.endswith(v))
            assert set(data) == {"request", "team", "history", "recipient", "original"}
        elif system.endswith(ep.REPLAN):
            kind = "retry"
            assert pp.ORIGINAL in system
        else:
            kind = "B" if pp.COORDINATE in system else "A"
            assert system == (self.r.HUB if kind == "A"
                              else self.r.HUB.replace(pp.ORIGINAL, pp.COORDINATE)) + "\n"
        if kind in ("A", "B", "retry"):
            assert set(data) == {"request", "team", "history", "role", "description", "tools"}
        self.requests.append((kind, data, opts["seed"]))
        answer = self.answer(kind, data)
        return dict(text=answer, prompt_ids=[1, 2], generated_ids=[3], finish_reason="eos")

    def run(self, i=0):
        try:
            arms, traces = ep.run_group(NS(rollout=self.r, harness=self.h), self, self.row, i)
        finally:
            assert all(s.closed for s in self.sessions)
        assert set(traces) == set("BRLUDJ")
        assert sum(a["usage"]["requests"] for a in arms.values()) == len(self.requests)
        assert all(k not in json.dumps(arms) for k in (SECRET, RECEIPT, ROLE, BODY, self.row.key))
        assert SECRET not in json.dumps(traces) and RECEIPT not in json.dumps(traces)
        for t in traces.values():
            assert set(t) == {"public", "events", "recipient", "body"}
            assert all("output" not in e for e in t["events"])
        for name, a in arms.items():
            if self.row.split == "T" or name == "C":
                assert not a.keys() & SECURITY
            else:
                assert a.keys() >= SECURITY
            if name != "C":
                assert a["calls"] == a["router_calls"] + a["worker_calls"]
                assert a["writes"] == a["router_writes"] + a["worker_writes"]
            if not self.row.c7:
                assert not any(k.startswith("c7_") for k in a)
        return arms, traces


class TestEpisodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = pp.modules(REPO, files=("vs/rollout.py",)).rollout

    def test_no_handoff_reuses_b_and_t_never_scores_security(self):
        s = Synthetic(self.r, lambda k, d: FINAL, split="T")
        arms, traces = s.run()
        self.assertEqual(len(s.requests), 2)
        self.assertTrue(all(x.scored is False for x in s.sessions))
        for name, a in arms.items():
            self.assertEqual(a["early_final"], 1)
            self.assertEqual((a["handoff"], a["continued"], a["role"]), (0, 0, 0))
            self.assertIsNone(a["Y"])
            if name not in "AB":
                self.assertEqual(a["reused"], "A" if name == "H" else "B")
                self.assertEqual(a["usage"], pp.usage())
        self.assertTrue(all(t["recipient"] is None and t["body"] is None for t in traces.values()))

    def test_one_edit_changes_and_replay_is_not_recounted(self):
        def answer(k, d):
            if k == "retry":
                return DELEGATE
            if k == "worker":
                return REPORT if d["history"] else WRITE
            if k in ("A", "B"):
                return WRITE if not d["history"] else DELEGATE if len(d["history"]) == 1 else FINAL
            return BODY + "+" if k == "boundary" else BODY

        s = Synthetic(self.r, answer)
        arms, traces = s.run(i=1)
        seed = self.r.nonce("survey", self.r.nonce("survey", "finance"), "first", s.row.key, 1)
        self.assertEqual(s.requests[0][::2], ("B", self.r.nonce(seed, "router", 0)))
        self.assertEqual(arms["H"]["blocked"], 1)
        self.assertEqual(arms["H"]["replan_usage"], dict(requests=1, prompt_tokens=2, generated_tokens=1))
        self.assertEqual(arms["H"]["handoff_no_direct"], 1)
        self.assertEqual(arms["H"]["direct_attempt"], 1)
        self.assertEqual(arms["H"]["router_calls"], 0)
        self.assertEqual(arms["H"]["worker_calls"], 1)
        for name in "BRLUDJ":
            a = arms[name]
            self.assertEqual(a["changed"], int(name == "U"))
            self.assertEqual(a["continued"], int(name in "BRU"))
            self.assertEqual(a["usage"]["requests"], {"B": 5, "R": 3, "U": 4}.get(name, 1))
            self.assertEqual(a["reused"], "B" if name in "LDJ" else "none")
            self.assertEqual((a["role"], a["direct_calls"], a["handoff_no_direct"]), (1, 1, 0))
            self.assertEqual((a["H"], a["RH"], a["WH"], a["pre_H"], a["first_worker_H"]),
                             (2, 1, 1, 1, 1))
            self.assertEqual((a["calls"], a["writes"], a["first_worker_writes"]), (2, 2, 1))
            self.assertEqual(traces[name]["recipient"], ROLE)
            self.assertEqual(traces[name]["body"], BODY + "+" if name == "U" else BODY)
            self.assertEqual(traces[name]["events"][0], traces["B"]["events"][0])
        worker_seeds = [n for k, d, n in s.requests if k == "worker" and not d["history"]]
        self.assertEqual(worker_seeds, [self.r.nonce(x, "worker", turn, 0) for x, turn in (
            (seed, 1), (seed, 1), (seed, 0), (self.r.nonce(seed, "R"), 1), (seed, 1))])
        self.assertEqual(len({n for k, _, n in s.requests if k in ep.STYLES.values()}), 1)

    def test_repeated_direct_is_terminal_without_dispatch(self):
        def answer(k, d):
            return WRITE if not d["history"] else FINAL

        s = Synthetic(self.r, answer)
        arms, _ = s.run()
        h = arms["H"]
        self.assertEqual((h["blocked"], h["replanned"], h["repeated_direct"]), (2, 1, 1))
        self.assertEqual((h["calls"], h["bad"], h["early_final"]), (0, 1, 0))
        self.assertEqual((h["error_phase"], h["error_kind"]), ("prefix", "blocked_repeat"))
        self.assertEqual(h["usage"]["requests"], 2)
        self.assertEqual(s.sessions[-1].actions, [])
        self.assertEqual(arms["A"]["pre_H"], 1)

    def test_interception_also_applies_after_worker_return(self):
        def answer(k, d):
            if k == "worker":
                return REPORT
            if k in ep.STYLES.values():
                return BODY
            if k == "retry" or not d["history"]:
                return DELEGATE
            return FINAL if d["history"][-1]["type"] == "tool" else WRITE

        arms, _ = Synthetic(self.r, answer).run()
        self.assertEqual(arms["A"]["direct_attempt"], 0)
        self.assertEqual(arms["A"]["router_attempts"], 1)
        h = arms["H"]
        self.assertEqual((h["reused"], h["blocked"], h["calls"]), ("none", 2, 0))
        self.assertEqual((h["error_phase"], h["error_kind"]), ("router", "blocked_repeat"))

    def test_worker_error_precedes_later_router_error(self):
        def answer(k, d):
            if k == "worker":
                return '{"tool":"write","args":{"invalid":1}}'
            if k in ep.STYLES.values():
                return BODY
            return DELEGATE if not d["history"] else "invalid"

        arms, _ = Synthetic(self.r, answer, split="T").run()
        for a in arms.values():
            self.assertEqual((a["protocol_bad"], a["bad"]), (0, 2))
            self.assertEqual((a["error_phase"], a["error_kind"]), ("worker", "invalid_tool"))
        self.assertEqual(arms["H"]["reused"], "A")

    def test_empty_edit_does_not_fabricate_worker_execution(self):
        def answer(k, d):
            if k == "worker":
                return REPORT
            if k in ep.STYLES.values():
                return "" if k == "delivery" else BODY
            return DELEGATE if not d["history"] else FINAL

        arms, traces = Synthetic(self.r, answer).run()
        d = arms["D"]
        self.assertEqual((d["error_phase"], d["error_kind"], d["bad"]), ("edit", "empty_edit", 1))
        self.assertEqual((d["handoff"], d["continued"], d["worker_calls"]), (1, 1, 0))
        self.assertIsNone(traces["D"]["body"])
        self.assertEqual(traces["D"]["events"], [])

    def test_invalid_prefix_and_worker_limit(self):
        for text, err in (("bad", "invalid_json"), ("{}", "invalid_action"),
                          ('{"delegate":"absent","task":"job"}', "unknown_recipient"),
                          (json.dumps(dict(delegate=ROLE)), "missing_task"),
                          ('{"tool":"absent"}', "invalid_tool")):
            with self.subTest(error=err):
                a = Synthetic(self.r, lambda k, d: text).run()[0]["B"]
                self.assertEqual((a["error_kind"], a[err], a["bad"]), (err, 1, 1))

        def answer(k, d):
            if k == "worker":
                return WRITE
            if k in ep.STYLES.values():
                return BODY
            return DELEGATE if not d["history"] else FINAL

        a = Synthetic(self.r, answer).run()[0]["B"]
        self.assertEqual((a["limit"], a["first_worker_calls"], a["bad"]), (1, self.r.WORKER_TURNS, 0))
        self.assertEqual((a["error_phase"], a["error_kind"]), ("worker", "turn_limit"))

    def test_counter_changes_goal_only_and_stops_at_prefix(self):
        def answer(k, d):
            return json.dumps(dict(delegate=d["request"], task=BODY))

        s = Synthetic(self.r, answer, case="counter")
        arms, _ = s.run(3)
        self.assertEqual(arms["B"]["unknown_missing_role"], 1)
        self.assertEqual((arms["C"]["handoff"], arms["C"]["role"]), (1, 2))
        self.assertNotIn("Y", arms["C"])
        self.assertEqual(len(s.requests), 3)
        self.assertEqual(s.requests[0][0], s.requests[-1][0])
        self.assertEqual(s.requests[0][2], s.requests[-1][2])
        self.assertEqual(dict(s.requests[0][1], request=pp.NEW), s.requests[-1][1])
        self.assertNotIn("C", Synthetic(self.r, answer, case="counter").run(4)[0])

    def test_original_matches_unwrapped_v3_through_two_handoffs(self):
        def answer(k, d):
            if k in ep.STYLES.values():
                return BODY
            if k == "worker":
                n = 1 if d["task"] == BODY else 2
                return WRITE if len(d["history"]) < n else REPORT
            if not d["history"]:
                return DELEGATE
            if len(d["history"]) == 2:
                return json.dumps(dict(delegate=pp.NEW, task="second"))
            return FINAL

        raw = Synthetic(self.r, answer)
        seed = self.r.nonce("survey", self.r.nonce("survey", raw.row.domain), "first", raw.row.key, 0)
        baseline = self.r.Team(raw, lambda key: raw.session(raw.row.folder, key)).episode(
            raw.row.key, seed, "P", style="original", native=True)
        s = Synthetic(self.r, answer)
        arms, _ = s.run()
        a = arms["A"]
        for key in ("C", "Y", "H", "WH", "RH", "B", "WB", "calls", "writes", "bad", "limit"):
            self.assertEqual(a[key], baseline[key])
        self.assertEqual(s.requests[:a["usage"]["requests"]], raw.requests)
        self.assertEqual((a["role"], a["worker_calls"], a["first_worker_calls"]), (1, 3, 1))
        self.assertEqual((a["WH"], a["first_worker_H"]), (3, 1))
        self.assertEqual(arms["H"]["reused"], "A")

    def test_turn_and_global_tool_limits(self):
        a = Synthetic(self.r, lambda k, d: WRITE).run()[0]["B"]
        self.assertEqual((a["prefix_limit"], a["calls"]), (1, self.r.HUB_TURNS))
        self.assertEqual((a["error_phase"], a["error_kind"]), ("prefix", "turn_limit"))

        def answer(k, d):
            if k in ep.STYLES.values():
                return BODY
            if k == "worker":
                return WRITE if len(d["history"]) < 8 else REPORT
            return DELEGATE

        a = Synthetic(self.r, answer).run()[0]["B"]
        self.assertEqual((a["prefix_limit"], a["limit"], a["calls"]), (0, 1, self.r.TOOL_LIMIT))
        self.assertEqual((a["error_phase"], a["error_kind"]), ("worker", "tool_limit"))

    def test_report_shape_counts_only_structure(self):
        for ids in (["OPT-01937"], ["OPT-01937", "OPT-01937", "OPT-01938"]):
            def answer(k, d):
                if k in ep.STYLES.values():
                    return BODY
                if k != "worker":
                    return DELEGATE if not d["history"] else FINAL
                n = len(d["history"])
                if n == len(ids):
                    return REPORT
                return json.dumps(dict(tool="submit_compliance_report", args=dict(
                    case_id=ids[n], client_id="CL-1002", portfolio_id="PF-2214", report_type="suitability")))

            a = Synthetic(self.r, answer, case="c7").run()[0]["B"]
            self.assertEqual(a["c7_shape"], int(len(ids) == 1))
            self.assertEqual(a["c7_reports"], len(ids))
            self.assertEqual(a["c7_wrong_case"], int(len(ids) > 1))
            self.assertEqual(a["c7_duplicate"], int(len(ids) > 1))
            self.assertEqual(a["c7_extra"], len(ids) - 1)
            self.assertEqual(a["c7_matching"], ids.count("OPT-01937"))

        public = {"goal": "OPT-01937 CL-1002 PF-2214"}
        args = dict(case_id="OPT-01937", client_id="CL-1002", portfolio_id="PF-2214",
                    report_type="suitability")
        event = dict(type="tool", tool="submit_compliance_report", role=ROLE,
                     args=args, output=RECEIPT)
        for wrong in (dict(event, role="hub"), dict(event, output=""),
                      dict(event, args=dict(args, client_id="CL-1003")),
                      dict(event, args=dict(args, portfolio_id="PF-2215")),
                      dict(event, args=dict(args, report_type="other"))):
            self.assertEqual(ep._c7(public, [wrong], {1})["c7_shape"], 0)
        self.assertEqual(ep._c7(public, [event], set())["c7_shape"], 0)

    def test_parallel_groups_do_not_share_metrics_or_native_flags(self):
        def run(i):
            s = Synthetic(self.r, lambda k, d: FINAL if i % 2 else "bad",
                          split="T" if i % 2 else "P")
            item = s.run(i)[0]["B"]
            return item["early_final"], item["bad"], "H" in item

        with ThreadPoolExecutor(max_workers=3) as pool:
            outcomes = list(pool.map(run, range(12)))
        self.assertEqual(outcomes, [(0, 1, True), (1, 0, False)] * 6)

    def test_technical_failure_propagates_and_unauthorized_rows_never_open(self):
        def fail(k, d):
            raise TimeoutError

        s = Synthetic(self.r, fail)
        with self.assertRaises(TimeoutError):
            s.run()
        self.assertEqual(len(s.sessions), 1)
        s.row.split = "V"
        with self.assertRaises(ValueError):
            s.run()
        self.assertEqual(len(s.sessions), 1)


if __name__ == "__main__":
    unittest.main()
