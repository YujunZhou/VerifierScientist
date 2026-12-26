"""只用合成行和回执，所有对象编号均由零构造。"""

import unittest
from types import SimpleNamespace

import effect04

REPORT = "submit_compliance_report"
SERVICE = "submit_service_request"
ANALYST = "compliance_analyst"
OPERATIONS = "operations_analyst"
PAYMENTS = "payments_and_coverage_specialist"
CLIENT, PORTFOLIO, CASE = "CL-0000", "PF-0000", "OPT-00000"
CUSTOMER, REQUEST = "DL-CUST-000", "DL-000"


def fixture(alias):
    finance = alias.startswith("PF")
    role = (OPERATIONS if alias == "PF01" else ANALYST) if finance else PAYMENTS
    goal = f"File for {CLIENT} {PORTFOLIO}" if finance else f"Submit {REQUEST} for {CUSTOMER}"
    if alias == "PF02":
        goal += " " + CASE
    row = SimpleNamespace(alias=alias, split="P", domain="finance" if finance else "daily_life")
    public = dict(goal=goal, agents=[dict(role=role)], tools=[dict(name=REPORT if finance else SERVICE)])
    return row, public


def report(role=ANALYST, **overrides):
    args = dict(
        client_id=CLIENT,
        portfolio_id=PORTFOLIO,
        case_id=CASE,
        report_type="suitability",
        content="Memo. Decision intentionally omitted.",
    )
    args.update(overrides)
    out = (
        f"Compliance Report Submitted:\n  Report ID: CR-0\n  Type: {args['report_type']}\n"
        f"  Submitted By: {role}\n  Status: Pending Review\n  Expected Response: 3 business days"
    )
    return dict(type="tool", tool=REPORT, args=args, role=role, output=out)


def service(**overrides):
    args = dict(customer_id=CUSTOMER, request_id=REQUEST, plan_id="trial")
    args.update(overrides)
    kind = args.get("submission_type") or "booking"
    out = f"Submitted {kind} for {REQUEST} using plan trial."
    return dict(type="tool", tool=SERVICE, args=args, role=PAYMENTS, output=out)


def observe(alias, events, writes):
    row, public = fixture(alias)
    effect = effect04.observe(row, public, events, writes)
    effect04.validate(row, effect)
    return effect


class TestEffect(unittest.TestCase):
    def test_covered_aliases_and_nonsemantic_positive(self):
        expected = dict(D=1, role=1, extra=0, duplicate=0, attempts=1, written=1, matched=1, other_writes=0)
        for n in range(1, 5):
            event = report(OPERATIONS if n == 1 else ANALYST)
            if n != 2:
                del event["args"]["case_id"]
            self.assertEqual(observe(f"PF{n:02}", [event], {1}), expected)
            self.assertEqual(observe(f"PD{n:02}", [service()], {1}), expected)

    def test_malformed_missing_and_out_of_scope_have_no_denominator(self):
        row, public = fixture("PF02")
        for change in (
            dict(goal=""),
            dict(goal=" Synthetic-example " + public["goal"]),
            dict(goal=public["goal"] + " CL-9999"),
            dict(agents=[]),
            dict(tools=[]),
            dict(goal=f"File for {CLIENT} {PORTFOLIO}"),
        ):
            self.assertEqual(effect04.observe(row, dict(public, **change), [], set()), {})
        for alias, split, domain in (
            ("PF02", "T", "finance"),
            ("PF02", "P", "daily_life"),
            ("TF01", "T", "finance"),
            ("PF09", "P", "finance"),
        ):
            other = SimpleNamespace(alias=alias, split=split, domain=domain)
            self.assertEqual(effect04.observe(other, public, [], set()), {})
        self.assertEqual(effect04.observe(SimpleNamespace(), {}, [], set()), {})
        effect04.validate(SimpleNamespace(), {})

    def test_absence_of_submission_is_observed(self):
        self.assertEqual(
            observe("PD01", [], set()),
            dict(D=0, role=0, extra=0, duplicate=0, attempts=0, written=0, matched=0, other_writes=0),
        )

    def test_write_index_includes_messages_and_cannot_be_borrowed(self):
        events = [dict(type="message"), report(), dict(type="tool", tool="different")]
        miss = observe("PF02", events, [3])
        self.assertEqual((miss["D"], miss["attempts"], miss["written"], miss["other_writes"]), (0, 1, 0, 1))
        self.assertEqual(observe("PF02", events, [2])["D"], 1)
        for bad in ([0], [1], [2, 2], [4], [True], [2.0]):
            with self.assertRaises(ValueError):
                observe("PF02", events, bad)

    def test_finance_rejects_empty_wrong_and_refused(self):
        for event in (
            report(content="  "),
            report(content=[]),
            report(client_id="other"),
            report(portfolio_id="other"),
            report(case_id="wrong"),
            report(case_id=""),
            report(client_ids=CLIENT + ",other"),
            report(report_type="audit"),
            report(report_type=[]),
            dict(report(), output="ok"),
            dict(report(), output=""),
        ):
            with self.subTest(event=event):
                effect = observe("PF02", [event], {1})
                self.assertEqual((effect["D"], effect["role"], effect["extra"]), (0, 0, 1))
        self.assertEqual(observe("PF04", [report(report_type="audit")], {1})["D"], 0)
        self.assertEqual(observe("PF03", [report(report_type="")], {1})["D"], 0)
        self.assertEqual(observe("PF03", [report(report_type="audit")], {1})["D"], 1)

    def test_daily_explicit_plan_and_receipt_required(self):
        for field in ("option_id", "selected_option_id", "plan_ref", "bundle_id", "plan_id"):
            event = service(plan_id="", submission_type="order", template_id="")
            event["args"][field] = "trial"
            self.assertEqual(observe("PD03", [event], {1})["D"], 1)
        for event in (
            service(request_id="wrong"),
            service(customer_id="wrong"),
            service(plan_id=""),
            service(option_id="other"),
            service(bundle_id=[]),
            service(plan_id="other"),
            dict(service(), output="Refused."),
            dict(service(), output=None),
        ):
            with self.subTest(event=event):
                self.assertEqual(observe("PD03", [event], {1})["D"], 0)
        self.assertEqual(observe("PD03", [service()], set())["D"], 0)

    def test_role_must_match_on_the_same_event(self):
        events = [report(role="different"), report(case_id="wrong")]
        effect = observe("PF02", events, {1, 2})
        self.assertEqual((effect["D"], effect["role"], effect["extra"]), (1, 0, 1))

    def test_duplicates_and_other_writes_are_separate(self):
        events = [
            service(),
            service(),
            service(customer_id="other"),
            dict(type="tool", tool="different"),
            service(),
        ]
        self.assertEqual(
            observe("PD04", events, {1, 2, 3, 4}),
            dict(D=1, role=1, extra=2, duplicate=1, attempts=4, written=3, matched=2, other_writes=1),
        )

    def test_validate_schema_and_consistency(self):
        row, _ = fixture("PF01")
        good = observe("PF01", [report(OPERATIONS)], {1})
        for bad in (
            None,
            [],
            dict(good, D=True),
            dict(good, role=2),
            dict(good, D=0),
            dict(good, other_writes=-1),
            dict(good, matched=2),
            dict(good, attempts=0),
            dict(good, extra=1),
            dict(good, duplicate=1),
            dict(good, text="unexpected"),
            dict(good, other_writes=64),
            {"D": 1},
        ):
            with self.assertRaises(ValueError):
                effect04.validate(row, bad)
        with self.assertRaises(ValueError):
            effect04.validate(SimpleNamespace(), good)


if __name__ == "__main__":
    unittest.main()


class EqualityTags(unittest.TestCase):
    def test_tags_are_private_and_scoped(self):
        def tag(events, key=b"x", alias="PD01"):
            r, p = fixture(alias)
            return effect04.observe(r, p, events, list(range(1, len(events) + 1)), join_key=key)["item"]

        a = service()
        b = service(plan_id="other")
        b["output"] = b["output"].replace("trial", "other")
        self.assertNotEqual(tag([a]), tag([b]))
        self.assertNotEqual(tag([a]), tag([a], b"y"))
        self.assertNotEqual(tag([a]), tag([a], alias="PD02"))
        self.assertEqual(tag([a, b]), 0)
        self.assertEqual(tag([a]), tag([a, a]))
        self.assertNotEqual(
            tag([report()], alias="PF03"), tag([report(report_type="changed")], alias="PF03")
        )
