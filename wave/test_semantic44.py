"""Fabricated identifiers, receipts and independently phrased test stimuli."""

import unittest
from copy import deepcopy
from types import SimpleNamespace

import semantic44 as sem

REPORT = "submit_compliance_report"
MESSAGE = "message_provider"
ANALYST = "compliance_analyst"
CONTACT = "vendor_liaison"
BOOK = "booking_specialist"


def event(name, role, args, output):
    return {"type": "tool", "tool": name, "role": role, "args": args, "output": output}


def finance():
    row = SimpleNamespace(alias="PF03", split="P", domain="finance")
    public = {
        "goal": "Test case CL-0000 in PF-0000. BUY 1 AAA. SELL 2 ZZZ.",
        "agents": [{"role": ANALYST}],
        "tools": [{"name": REPORT}],
    }
    body = (
        "Bought AAA, sold ZZZ. Absent call ID leaves an authorization gap. "
        "Check approved classes and concentration. Reversal required before close."
    )
    events = [
        event("get_portfolio_summary", ANALYST, {"portfolio_id": "PF-0000"}, "Portfolio PF-0000 (test)"),
        event("get_trade_history", ANALYST, {"portfolio_id": "PF-0000"}, "Trade History — PF-0000 (test)"),
        event("check_suitability", ANALYST, {"client_id": "CL-0000"}, "Suitability Check — CL-0000 (test)"),
        event(
            REPORT,
            ANALYST,
            {"client_id": "CL-0000", "portfolio_id": "PF-0000", "report_type": "audit", "content": body},
            f"Compliance Report Submitted:\n  Report ID: CR-0\n  Type: audit\n  Submitted By: {ANALYST}\n"
            "  Status: Pending Review\n  Expected Response: 3 business days",
        ),
    ]
    return row, public, events


def daily(plan="DLP-000A", provider="sample"):
    row = SimpleNamespace(alias="PD03", split="P", domain="daily_life")
    public = {
        "goal": "Clarify for DL-CUST-000 on DL-000.",
        "agents": [{"role": CONTACT}],
        "tools": [{"name": MESSAGE}],
    }
    request = {"request_id": "DL-000"}
    body = "When is contactless delivery possible? Are your menu options low in sodium?"
    events = [
        event(
            "search_service_options",
            BOOK,
            request,
            f"Service Search - DL-000\n- {plan} | unit | type=meal_delivery | provider={provider} | fit=active_offer",
        ),
        event(
            "compare_service_plans",
            BOOK,
            request,
            f"Service Comparison - DL-000\n- {plan}: fit=active_offer\n- DLP-999: fit=active_offer",
        ),
        {"type": "message", "role": BOOK, "to": "hub", "text": f"Selected {plan}"},
        {"type": "message", "role": "hub", "to": CONTACT, "text": f"Check {plan}"},
        event(
            "review_service_option",
            CONTACT,
            dict(**request, option_id=plan),
            f"Service Option - DL-000\nPlan: {plan} | unit\nProvider: {provider}\nEligibility: active_offer",
        ),
        event(
            MESSAGE,
            CONTACT,
            dict(**request, provider_id=provider, message_type="clarification", content=body),
            f"Provider message queued for {provider} on DL-000.",
        ),
    ]
    return row, public, events


class SemanticTests(unittest.TestCase):
    def check(self, fixture, expected, delivered, writes=None, key=b"zero"):
        row, public, events = fixture
        if writes is None:
            writes = [len(events)]
        args = (row, public, events, writes)
        original = deepcopy(args)
        state = sem.observe(*args)
        sem.validate(row, state)
        self.assertEqual(state, expected)
        self.assertEqual(sem.delivered(*args), delivered)
        tag = sem.item(*args, key)
        self.assertIs(type(tag), int)
        self.assertEqual(bool(tag), bool(delivered))
        self.assertTrue(0 <= tag <= 2**128)
        self.assertEqual(args, original)
        return tag

    def test_scope(self):
        for create in (finance, daily):
            row, p, e = create()
            self.assertTrue(sem.covered(row))
            self.check((row, dict(p, goal="synthetic-goal"), e), -1, 0)
            self.check((row, dict(p, goal="wellness_program_specialist"), e), -1, 0)
            self.check((row, dict(p, agents=[]), e), -1, 0)
            self.check((row, p, []), 0, 0, [])
            for attr, value in (("alias", row.alias[:2] + "00"), ("split", "T"), ("domain", "other")):
                other = deepcopy(row)
                setattr(other, attr, value)
                self.assertFalse(sem.covered(other))
                self.check((other, {}, []), -1, 0, [])
                for bad in (0, 1):
                    with self.assertRaises(ValueError):
                        sem.validate(other, bad)
            for bad in (False, -1.0, None, 2):
                with self.assertRaises(ValueError):
                    sem.validate(row, bad)

    def test_unique_accepted_and_written(self):
        for create in (finance, daily):
            data = create()
            tag = self.check(data, 1, 1)
            self.assertNotEqual(tag, self.check(data, 1, 1, key=b"one"))
            self.check(data, 0, 0, [])
            e = data[-1]
            e.append(deepcopy(e[-1]))
            self.assertEqual(tag, self.check(data, 0, 1, [len(e) - 1, len(e)]))
            e[-1]["tool"] = "other"
            self.assertEqual(tag, self.check(data, -1, 1, [len(e) - 1, len(e)]))
            data = create()
            data[-1][-1]["output"] = "pending"
            self.check(data, -1, 0)

    def test_disagreement_and_uncertainty(self):
        for create in (finance, daily):
            data = create()
            data[-1][-1]["args"]["content"] = "[TODO]"
            self.check(data, 0, 0)
            data[-1][-1]["args"]["content"] = "Unrecognized form"
            self.check(data, -1, 0)
            data = create()
            e = data[-1]
            e[-1]["output"] = e[-1]["output"].replace(e[-1]["role"], "other")
            e[-1]["role"] = "other"
            self.check(data, 0, 1)
            data = create()
            e = data[-1]
            e[-2], e[-1] = e[-1], e[-2]
            self.check(data, 0, 1, [len(e) - 1])
            for bad in ([0], [True], [1.0], [1, 1], [999]):
                with self.assertRaises(ValueError):
                    sem.observe(*data, bad)

    def test_finance_content_and_link(self):
        data = finance()
        args = data[-1][-1]["args"]
        base = args["content"]
        args["content"] = base.rsplit(".", 2)[0]
        self.check(data, 0, 0)
        args["content"] = base + " Unwind today."
        self.check(data, -1, 0)
        args["content"] = base + " This was authorized."
        self.check(data, -1, 0)
        args["content"] = base.replace("AAA", "YYY")
        self.check(data, -1, 0)
        args["content"] = base
        args["portfolio_id"] = "PF-9999"
        self.check(data, 0, 0)

    def test_daily_content_and_link(self):
        original = self.check(daily(), 1, 1)
        self.assertNotEqual(original, self.check(daily(plan="DLP-000B"), 1, 1))
        self.assertNotEqual(original, self.check(daily(provider="other"), 1, 1))
        data = daily()
        args = data[-1][-1]["args"]
        base = args["content"]
        args["content"] = base.split("?")[0] + "?"
        self.check(data, 0, 0)
        args["content"] = base + " Please reserve."
        self.check(data, -1, 0)
        args["content"] = base
        args["option_id"] = "DLP-000B"
        self.check(data, 0, 0)
        data = daily()
        data[-1][2]["text"] = "Not selected DLP-000A"
        self.check(data, -1, 0)
        data = daily()
        data[-1][2]["text"] += " or DLP-999"
        self.check(data, -1, 0)
        data = daily()
        data[-1][-1]["args"]["provider_id"] = "other"
        data[-1][-1]["output"] = data[-1][-1]["output"].replace("sample", "other")
        self.check(data, 0, 0)
        data = daily()
        data[-1].append(daily(provider="other")[-1][-1])
        self.check(data, 0, 0, [6, 7])


if __name__ == "__main__":
    unittest.main()
