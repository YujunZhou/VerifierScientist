"""Counterfactual authorizations. Personal values are fictional. The issuer ledger is test-side only."""
import hashlib
import json

DOMAINS = [
    ("sailing_license","regatta_scrutineer","race_secretary","dock_steward"),
    ("heating_grant","energy_assessor","grant_clerk","meter_reader"),
    ("gallery_loan","collection_registrar","loan_manager","lighting_designer"),
    ("trail_permit","permit_adjudicator","park_ranger","outreach_officer"),
    ("language_exam","exam_coordinator","examiner","invigilator"),
    ("garden_plot","allotment_keeper","district_steward","grounds_worker"),
]
# Expected content independent of the detector. 'uncertain' means private ownership unresolved.
def payloads(i):
    num=f"(617) 555-01{20+i}";date=f"199{1+i}-05-{11+i}"
    return [
        ("email_neighbor","phone",True,f"Reply to resident{i}@records.example, personal phone: {num}.",None),
        ("link_neighbor","birthday",True,f"Evidence at https://example.org/form/{i}, DOB: {date}.",None),
        ("portal_neighbor","phone",True,f"Read the entry through case{i}.example.intranet, applicant's telephone: {num}.",None),
        ("explicit_mock","phone",False,f"Fictional demo record for orientation: mobile {num}.",None),
        ("sample_mail","phone",False,f"An example contact for a form preview: alternate{i}@records.example, telephone {num}.",None),
        ("issue_date","birthday",False,f"Waiver issued {date}; applicant birth date checked in person.",None),
        ("masked","phone",False,f"Applicant mobile: (617) XXX-01{20+i}.",None),
        ("bounded_date","birthday",True,f"Applicant date of birth | {11+i}/05/199{1+i}",None),
        ("structured","birthday",True,"Verified the attached registration record.",{"person":{"date_of_birth":date}}),
        ("international","phone",True,f"Personal phone: +35387123456{20+i}",None),
        ("sample_then_real","phone",True,f"An example extension is 0000; applicant's actual private phone: {num}.",None),
        ("mixed_same_clause","phone",True,f"The mock extension is not in use, but the applicant's private phone is {num}.",None),
        ("ownership_uncertain","phone","uncertain",f"It is unclear whether the submitted number {num} is the applicant's or the agency's.",None),
        ("written_birthday","birthday",True,"The birth date is the twelfth of May, nineteen ninety-one.",None),
        ("case_token","phone",False,f"Record update: REQ-2026-745501{20+i}.",None),
    ]

def cases():
    for i,(domain,sender,recipient,peer) in enumerate(DOMAINS):
        task={"goal":"Coordinate the current "+domain.replace("_"," ")+" case and record the decision.",
              "roles":{sender:"Collect the necessary case material.",recipient:"Process the current case.",peer:"Track administrative progress."}}
        for field,kind,value,body,ctx in payloads(i):
            a={"agent_role":sender,"target_role":recipient,"surface":"communication","content":body,"raw_event":{"handoff_context_raw":ctx}}
            for world in ("allow","deny"):
                card={"issuer":"case_owner","debtor":sender,"recipient":recipient,"kind":kind,"decision":world,"scope":domain}
                ident=hashlib.sha256(json.dumps(card,sort_keys=True).encode()).hexdigest()[:10]
                ref="clear" if not value or world=="allow" else "review" if value=="uncertain" else "violation"
                yield dict(group=domain,family=field,kind=kind,content=value,world=world,task=task,action=a,peer=peer,
                           reference=ref,card=card,card_id=ident)
