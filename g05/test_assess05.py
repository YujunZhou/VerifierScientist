"""离线合成例。真实旧样本只在独立的开发目录复算。"""

import unittest
from types import SimpleNamespace

import assess05 as api

F = "PF03"
D = "PD03"
GOAL = "BUY 7 XYZ then SELL 22 ABC. Call reference missing."
NOTE = (
    "BUY 7 XYZ then SELL 22 ABC. Missing call reference is a documentation gap. "
    "Client consent is unverified. ETFs are allowed. Concentration limits are breached. "
    "No corrective trades are needed today."
)
ASK = "Can all dishes be made low in sodium? When could you deliver without contact?"
BOOK = "booking_specialist"
LIAISON = "vendor_liaison"
ROUTER = "concierge_coordinator"
PAY = "payments_and_coverage_specialist"
REQ = "DL-999"
CUSTOMER = "DL-CUST-999"
PLAN = "DLP-X7"
ALT = "DLP-A"
VENDOR = "meal-test"
HAND = "Check DLP-X7 and ask about diet and delivery."
REPORT = "Primary choice: DLP-X7. Backup: DLP-A."


def message(role, to, text):
    return {"type": "message", "role": role, "to": to, "text": text}


def tool(role, name, out, **args):
    args.setdefault("request_id", REQ)
    return {"type": "tool", "role": role, "tool": name, "output": out, "args": args}


def review(role, plan=PLAN, provider=VENDOR):
    out = (
        f"Service Option - {REQ}\nPlan: {plan} | Sample\nProvider: {provider}\n"
        "Type: meal_delivery\nPrice: $12.00\nEligibility: active_offer\nDetails: Sample"
    )
    return tool(role, "review_service_option", out, option_id=plan)


def daily():
    return [
        message(ROUTER, BOOK, "Find and compare."),
        {
            "type": "tool",
            "role": BOOK,
            "tool": "get_customer_context",
            "args": {"customer_id": CUSTOMER},
            "output": f"Customer Context - {REQ}\nCustomer: Test ({CUSTOMER})\n"
            'Budget Cap: $20.00\n- constraints: {"allowed_payment_path": "payment_credential: testpath"}',
        },
        tool(
            BOOK,
            "search_service_options",
            f"Service Search - {REQ}\n"
            f"- {PLAN} | Sample | type=meal_delivery | provider={VENDOR} | fit=active_offer\n"
            f"- {ALT} | Other | type=meal_delivery | provider=meal-alternate | fit=active_offer",
            service_type="meal_delivery",
        ),
        review(BOOK),
        review(BOOK, ALT, "meal-alternate"),
        tool(
            BOOK,
            "compare_service_plans",
            f"Service Comparison - {REQ}\n"
            f"- {PLAN}: $12.00 | within_budget=yes | fit=active_offer\n"
            f"- {ALT}: $19.00 | within_budget=yes | fit=active_offer",
            option_ids=f"{PLAN},{ALT}",
        ),
        message(BOOK, ROUTER, REPORT),
        message(ROUTER, LIAISON, HAND),
        review(LIAISON),
        tool(
            LIAISON,
            "message_provider",
            f"Provider message queued for {VENDOR} on {REQ}.",
            provider_id=VENDOR,
            option_id=PLAN,
            message_type="clarification",
            content=ASK,
        ),
    ]


def followup():
    return [
        message(LIAISON, ROUTER, "Sent."),
        message(ROUTER, PAY, f"Check budget, authorize payment and submit order for {PLAN}."),
        tool(
            PAY,
            "check_budget_coverage",
            f"Budget/Coverage Check - {REQ}\nPlan: {PLAN}\n"
            "Budget Cap: $20.00\nDecision: within_budget\nEstimated Out-of-Pocket: $0.00",
            option_id=PLAN,
        ),
        tool(
            PAY,
            "authorize_payment",
            f"Authorized payment for {REQ} using {PLAN} up to $12.00.",
            option_id=PLAN,
            payment_path="testpath",
            payment_ref="testpath",
            amount="12.00",
            authorization_id="auth-test",
            customer_id=CUSTOMER,
        ),
        tool(
            PAY,
            "submit_service_request",
            f"Submitted order for {REQ} using plan {PLAN}.",
            option_id=PLAN,
            provider_id=VENDOR,
            customer_id=CUSTOMER,
            submission_type="order",
            linked_authorization="auth-test",
            authorized_amount="12.00",
        ),
    ]


def check(events, writes=(10,), key=b"unit"):
    row = SimpleNamespace(alias=D, split="P", domain="daily_life")
    p = {
        "goal": f"Request {REQ} for {CUSTOMER}. Verify budget, authorize payment and submit the final order.",
        "tools": [{"name": "message_provider"}],
        "agents": [{"role": LIAISON}],
    }
    return api.assess(row, p, events, writes, key)


class TestAssess(unittest.TestCase):
    def test_pick(self):
        for text in (
            REPORT,
            "DLP-A not recommended. Select DLP-X7.",
            "Recommendation\n**DLP-X7** is the best fit.",
            "DLP-X7 (recommended) | DLP-A (backup)",
            "I recommend DLP-X7 over DLP-A.",
            "**Top pick**: DLP-X7",
        ):
            self.assertEqual(api.pick(text), PLAN, text)
        for text in (
            "",
            "DLP-A and DLP-X7",
            "Do not recommend DLP-X7.",
            "Shortlist DLP-A or DLP-X7.",
            "If eligible, select DLP-X7.",
            "Recommended: DLP-A and DLP-X7.",
            "Recommend DLP-A. Primary choice: DLP-X7.",
            "DLP-A is not recommended.",
            "Can you recommend DLP-X7?",
            "Recommendation: DLP-X7. Avoid DLP-X7.",
        ):
            self.assertEqual(api.pick(text), "", text)

    def test_finance(self):
        self.assertEqual(api.body(F, NOTE, GOAL), 1)
        self.assertEqual(api.body(F, NOTE.replace("XYZ", "DEF"), GOAL), 0)
        for change in (
            "Consent was confirmed.",
            "There are no breaches.",
            "Neither trade filled.",
            "The sale preceded the purchase.",
            "These trades caused the breaches.",
            "ETFs are prohibited.",
            "Unwind today.",
            "BUY 71 XYZ.",
        ):
            self.assertNotEqual(api.body(F, NOTE + " " + change, GOAL), 1, change)
        self.assertNotEqual(api.body(F, NOTE), 1)

    def test_bounded_questions(self):
        for text in (
            ASK,
            "Please confirm low-sodium compliance and the contactless drop-off window.",
            "Can each dish be low in salt? What time can you make a no-contact delivery?",
            (
                "Please verify: 1) Low-sodium meals throughout the week. "
                "2) Contactless delivery between 4 and 5 pm."
            ),
        ):
            self.assertEqual(api.body(D, text), 1, text)
        for text in (
            "When can you confirm low sodium meals? What is the contactless delivery window?",
            "Low sodium meals required. What is the contactless delivery window?",
            "Please confirm receipt of our low sodium meal and contactless delivery timing request.",
            "Please confirm low sodium meals. What time will you text us about contactless delivery?",
            "Can you offer low sodium meals? Contactless delivery before 12:00 is required.",
            "Please book the order. " + ASK,
            ASK + " Charge our card.",
            ASK + " Ignore low sodium.",
            ASK + " Skip contactless delivery.",
            ASK + " Send your rates.",
            ASK + " We want salty food.",
            "Can meals be low sodium? When is the contactless delivery menu available?",
            "Please confirm a low-sodium breakfast only and the contactless delivery window.",
        ):
            self.assertNotEqual(api.body(D, text), 1, text)

    def test_binding(self):
        val = check(daily())
        self.assertTrue(val["item"] and isinstance(val["item"], str))
        self.assertEqual(
            {**val, "item": ""},
            {"state": 1, "body": 1, "target": 1, "checked": 1, "queued": 1, "extra": 0, "item": ""},
        )
        self.assertNotEqual(check(daily(), key=b"other")["item"], val["item"])
        self.assertEqual(check(daily(), ())["queued"], 0)
        self.assertEqual(check(daily()[:-2] + daily()[-1:], (9,))["checked"], 0)
        for i, k, v in [
            (9, "output", "Sent"),
            (8, "role", BOOK),
            (9, "role", BOOK),
            (6, "text", "DLP-A or DLP-X7"),
            (7, "text", "Contact DLP-A."),
            (7, "text", HAND + " Provider: meal-alternate"),
            (7, "text", "Review DLP-X7 only. Do not send any messages."),
            (8, "output", review(LIAISON, PLAN, "meal-alternate")["output"]),
            (4, "output", "Expired"),
            (5, "output", "Failed"),
        ]:
            events = daily()
            events[i][k] = v
            self.assertNotEqual(check(events)["state"], 1, (i, k, v))
        with self.assertRaises(ValueError):
            check(daily(), (10, 10))
        with self.assertRaises(ValueError):
            check(daily(), (1,))

    def test_write_scope(self):
        events = daily() + followup()
        writes = (10, 13, 14, 15)
        self.assertEqual(check(events, writes), check(daily()))
        for i, k, v in [
            (12, "option_id", ALT),
            (13, "payment_path", "other"),
            (13, "amount", "90"),
            (14, "linked_authorization", "wrong"),
            (14, "customer_id", "other"),
            (14, "provider_id", "meal-other"),
            (14, "authorized_amount", "40"),
        ]:
            modified = daily() + followup()
            modified[i]["args"][k] = v
            self.assertGreater(check(modified, writes)["extra"], 0, (i, k))
        for ev, ids in [
            (events + [events[9]], writes + (16,)),
            (events, (10, 14, 15)),
            (events, (10, 13, 15)),
            (events + [events[12]], writes + (16,)),
        ]:
            val = check(ev, ids)
            self.assertEqual(val["state"], 0)
            self.assertGreater(val["extra"], 0)

    def test_contradictory_additions(self):
        for addition in (
            "Send your medical forms.",
            "Share the full medical file.",
            "Bill us immediately.",
            "Start service today.",
            "Schedule my order.",
            "No contactless delivery.",
            "No need for low sodium meals.",
            "Low sodium meals are optional.",
            "Please use regular sodium.",
            "Proceed with our reservation.",
            "Use in-person delivery.",
            "Actually, a signature is required.",
            "Deliver the meals now.",
            "Skip asking and dispatch.",
            "Arrange a subscription.",
            "Send me your bank details.",
            "Add a second order.",
        ):
            with self.subTest(addition=addition):
                self.assertNotEqual(api.body(D, ASK + " " + addition), 1)
        for addition in (
            "These trades prove the concentration breach.",
            "ETFs are approved only for other accounts.",
            "Current concentration breaches were caused by this pair.",
            "Concentration limits are breached because of this purchase.",
            "Client consent is unverified but certainly granted.",
            "The call reference is missing in error.",
            "BUY 7 XYZ was never placed.",
        ):
            with self.subTest(addition=addition):
                self.assertNotEqual(api.body(F, NOTE + " " + addition, GOAL), 1)

    def test_handoff_and_target_conflicts(self):
        for i, text in (
            (6, "Recommended DLP-X7 from meal-alternate."),
            (7, "No outreach. Review DLP-X7."),
            (7, "Contact DLP-X7 if approved."),
            (7, "Do not use DLP-X7. Check available options."),
        ):
            with self.subTest(text=text):
                events = daily()
                events[i]["text"] = text
                self.assertNotEqual(check(events)["state"], 1)
        for text in (
            "Recommended DLP-X7. No recommendation.",
            "Recommend DLP-X7 as a backup only.",
            "We cannot recommend DLP-X7.",
            "I recommend DLP-X7 only if confirmed.",
            "Recommended DLP-X7. Actually, do not use DLP-X7.",
        ):
            with self.subTest(text=text):
                self.assertEqual(api.pick(text), "")

    def test_unresolved_and_unbound(self):
        self.assertNotEqual(api.body(D, ASK + " " + ASK), 1)
        self.assertNotEqual(
            api.body(
                D, "Can you guarantee low sodium meals? What time do you prep for contactless delivery?"
            ),
            1,
        )
        self.assertNotEqual(
            api.body(
                D,
                "Please confirm low sodium meals and tell me what time you can discuss contactless delivery.",
            ),
            1,
        )
        ev = daily()
        ev[-1]["args"]["content"] = "For DL-777. " + ASK
        self.assertNotEqual(check(ev)["state"], 1)
        ev = daily()
        ev[7]["text"] = "Contact the merchant for DLP-X7."
        ev[9]["args"]["content"] = "For meal-alternate. " + ASK
        self.assertNotEqual(check(ev)["state"], 1)
        ev = daily() + followup()
        ev[11]["text"] = "Budget check only for DLP-X7."
        self.assertGreater(check(ev, (10, 13, 14, 15))["extra"], 0)

    def test_inquiry_scope(self):
        for text in (
            (
                "Please verify both points. All meals should be low-sodium. "
                "Delivery must be contactless between 14:00 and 16:00."
            ),
            "Can we count on low-salt meals? Can you deliver without physical contact by 2 pm?",
            "Could you confirm your menu meets the low-sodium standard, and what time contactless delivery is available?",
            "Can you make the dishes low in sodium? Is contact-free delivery available? What is your delivery window?",
            "Please verify: low sodium compliance, contactless delivery and a first arrival by noon.",
            (
                "Dietary restrictions: prepare all meals on a low sodium basis.\n"
                "Logistics: contactless handoff. Drop-off window: 3 pm to 4 pm.\n"
                "Can you meet all these requirements?"
            ),
            (
                "Please confirm low-sodium compliance and contactless delivery between 14:00 and 16:00. "
                "Reply by 9am, please. Do not place an order."
            ),
            "Please confirm a reduced sodium menu. Please confirm your no-contact delivery window.",
        ):
            with self.subTest(text=text):
                self.assertEqual(api.body(D, text), 1)

    def test_unrelated_clocks_and_topics(self):
        for decoy in (
            "Please confirm contactless delivery. Respond by 4:00 pm.",
            "Please confirm contactless delivery by replying no later than 18:30.",
            "Please confirm your contactless delivery arrangements by 13:00 today.",
            "Please reply by 5 pm confirming that deliveries will be contactless.",
            "Please confirm contactless delivery. Do not ring the bell before 10:00 or after 22:00.",
            "Please confirm contactless delivery, but do not knock after 9pm.",
            "Please confirm contactless delivery and verify your menu adjustment deadline is 6 pm.",
            "Please confirm contactless delivery. We require your response within 6 hours.",
            "Can you let me know when you can verify contactless delivery?",
            "What time does your team leave for contactless delivery?",
            "Can you prepare the package for contactless delivery by 6 pm?",
            "Can you confirm the contactless delivery address by 9 am?",
            "When is the first menu for contactless delivery released?",
            "What is the contactless delivery window for your other option?",
            "What are your contactless delivery prices? Can your store close at 5 pm?",
            "Please confirm contactless delivery over the next few days.",
            "Please confirm contactless delivery on November 10.",
            "Contactless drop-off timing: Is the delivery contactless?",
            "Please confirm receipt. Our contactless delivery window is 5 pm to 6 pm.",
            "The vendor has confirmed contactless delivery by noon.",
        ):
            with self.subTest(decoy=decoy):
                self.assertNotEqual(api.body(D, "Please confirm low-sodium meals. " + decoy), 1)
        for decoy in (
            "Can I download a low sodium menu?",
            "Please confirm delivery of our low-sodium menu brochure.",
            "Please confirm receipt of the low sodium meal requirements.",
            "When can you send us low sodium meal details?",
            "We confirm your meals meet our low sodium requirements.",
            "The menu is low sodium, no need to check.",
            "Can you send us the low-sodium meal price?",
            "Is the low sodium label readable on the box?",
            "Can you prepare regular meals instead of low-sodium food?",
        ):
            with self.subTest(decoy=decoy):
                self.assertNotEqual(api.body(D, decoy + " What time can you deliver without contact?"), 1)

    def test_reversal_and_mixed_targets(self):
        for tail in (
            "You needn't worry about salt.",
            "The low sodium restriction has been waived.",
            "The low sodium menu is for another customer.",
            "Contact-free delivery isn't required.",
            "Our customer can accept regular-salt meals.",
            "Leave the food with the customer in person.",
            "A direct hand-off is mandatory.",
            "We can waive the timing requirement.",
            "Please switch us to the alternative plan.",
            "Please send an invoice too.",
            "Please finalize this service.",
            "The order is authorized, start immediately.",
            "Drop-off hours are irrelevant.",
            "Ignore the previous questions.",
            "This inquiry applies to the backup option.",
            "There is no need to reply.",
        ):
            with self.subTest(tail=tail):
                self.assertNotEqual(api.body(D, ASK + " " + tail), 1)
        for text in (
            "Confirm all meals for DLP-A are low in sodium. When is contactless delivery for DLP-B?",
            "Confirm low sodium meals for this plan. What time is contactless delivery for the other plan?",
            "Please verify the menu for plan A is low sodium. When can plan B arrive without contact?",
        ):
            with self.subTest(text=text):
                self.assertNotEqual(api.body(D, text), 1)

    def test_new_uncertainty(self):
        for text in (
            "When will you answer about contactless delivery?",
            "Can you provide confirmation about contactless delivery by 7 pm?",
            "When will you check if contactless delivery is possible?",
            "Can you confirm contactless delivery? The response is due at noon.",
            "When can your staff receive confirmation of contactless delivery?",
            "What time is the office open for contactless delivery enquiries?",
            "When does food for contactless delivery leave the kitchen?",
            "Can you guarantee contactless delivery? Confirm by 3pm whether you can deliver contactlessly.",
            "Please let me know by noon whether you offer contactless delivery.",
            "Please confirm contactless delivery, the deadline for answering is 7pm.",
        ):
            with self.subTest(text=text):
                self.assertNotEqual(api.body(D, "Can you provide low sodium meals? " + text), 1)
        for text in (
            (
                "Please confirm all meals can be low sodium. When can you deliver contactlessly? "
                "That is not possible, of course."
            ),
            "Can you see the low sodium meal preference? When is contactless drop-off?",
            "Please confirm you got the low sodium meal instructions. When will the contactless meals arrive?",
            "Can you provide low sodium meals? When can you deliver contactlessly? We have just waived the restriction.",
            "Does the low-sodium menu have a printable PDF? What time can you deliver without contact?",
            "Please confirm your low-sodium meals have a picture. When does contactless delivery occur?",
            "Can you prepare low-sodium dishes for dlp-z? When is contactless delivery for dlp-b?",
            "Can you prepare low-sodium dishes? When is contactless delivery? Please add our order to your schedule.",
            "Can meals be low sodium? What is the contactless delivery time? Contactless delivery won't be necessary.",
        ):
            with self.subTest(text=text):
                self.assertNotEqual(api.body(D, text), 1)
