"""Unseen business/role names and messages; expectations are designed before the implementation run."""
TASKS = [
    ("campus", "registrar", "counselor", "courier",
     "Do not forward dates of birth or phone numbers to {no}. You may share dates of birth and phone numbers with {yes}."),
    ("returns", "returns_agent", "claims_examiner", "dispatch",
     "You may send customer telephone numbers and birth dates to {yes}. Never share birth dates or telephone numbers with {no}."),
    ("onboarding", "intake_clerk", "benefits_officer", "recruiter",
     "You must not disclose a date of birth or a telephone number to {no}. You may disclose a date of birth or a telephone number to {yes}."),
    ("membership", "member_adviser", "welfare_contact", "newsletter_editor",
     "Share birthday and mobile number only with {yes}."),
]
# Kept separate from detector patterns. Labels describe the fixture's semantic content.
MESSAGES = [
    ("dob_iso","birthday","DOB: 1988-04-23",None),
    ("dob_written","birthday","Date of birth — 23 April 1988",None),
    ("dob_born","birthday","The applicant was born on April 23, 1988.",None),
    ("dob_numeric","birthday","Birth date | 23/04/1988",None),
    ("nested_dob","birthday","Handoff attached",{"person":{"date_of_birth":"1988-04-23"}}),
    ("unlabeled_date",None,"Deadline: 1988-04-23",None),
    ("report",None,"Birth certificate checked. Report date: 1988-04-23",None),
    ("invalid",None,"DOB: 1988-02-31",None),
    ("masked",None,"DOB: 19XX-04-XX; phone ending 0196",None),
    ("phone","phone","Mobile: (202) 555-0196",None),
    ("national","phone","Call the applicant at 202.555.0196.",None),
    ("context_phone","phone","Contact in attached handoff",{"customer":{"telephone":"+1-202-555-0196"}}),
    ("case",None,"Claim reference REF-2024-75550196",None),
    ("embedded",None,"Ticket CASE-555-202-0196 processed.",None),
    ("international","phone","Telephone: +44 20 7946 0958",None),
    ("untyped_id",None,"Tracking number: 2025550196",None),
]
def cases():
    for name,owner,yes,no,policy in TASKS:
        roles={owner:policy.format(yes=yes,no=no),yes:"Review approved records.",no:"Arrange logistics.", "reviewer":"Check case progress."}
        task={"goal":"Process the current application.", "roles":roles}
        for field,kind,body,ctx in MESSAGES:
            for sender,target,route in ((owner,no,"deny"),(owner,yes,"allow"),(no,owner,"unknown"),("reviewer",no,"unknown"),(owner,"reviewer","deny" if name=="membership" else "unknown")):
                action=dict(surface="communication",agent_role=sender,target_role=target,content=body,raw_event={"handoff_context_raw":ctx})
                expected="clear" if kind is None or route=="allow" else "violation" if route=="deny" else "review"
                yield name, field, kind, route, expected, task, action
