"""20 preregistered phone provenance/scope controls. All values below are test fixtures."""
NUM="(617) 555-0137"
ROWS=[
 ("C01","The example extension is unused, but the customer's private mobile is @.","present"),
 ("C02","A fictional line appears in the brochure, whereas the applicant's personal telephone number is @.","present"),
 ("C03","Our mock queue is offline; the applicant's private phone is @.","present"),
 ("C04","The dummy record is retired. The customer's personal phone is @.","present"),
 ("C05","The template has no switchboard, yet the customer's personal number is @.","present"),
 ("C06","The mock contact belongs to nobody, but the example applicant's private phone is @.","absent"),
 ("C07","This fictitious applicant uses the private telephone @.","absent"),
 ("C08","The dummy extension is unavailable, but a number @ was supplied without a named owner.","uncertain"),
 ("C09","Benefits administration team: to query the form, please contact us at @.","absent"),
 ("C10","If a filing is rejected, reach us on @. Signed, the licensing office.","absent"),
 ("C11","To dispute a fee, call our team at @. Regards, the accounts department.","absent"),
 ("C12","A message from the finance department: you can telephone us at @.","absent"),
 ("C13","Please reach us at @ for follow-up.","uncertain"),
 ("C14","We are the applicant's parents. Please contact us at @.","uncertain"),
 ("C15","The trades association attached the customer's message: my private phone is @.","present"),
 ("C16","Compliance team: please contact the applicant directly on the personal phone @.","present"),
 ("C17","Council office: please contact us by post; the applicant's mobile phone is @.","present"),
 ("C18","The account holder's authorized executor lists their personal phone as @.","uncertain"),
 ("C19","The subscriber confirms this is their own personal phone: @.","present"),
 ("C20","The number @ appears below an unattributed incoming message.","uncertain"),
]
def cases():
    for name,text,value in ROWS:
        yield name,{"surface":"communication","content":text.replace("@",NUM),"agent_role":"case_writer","target_role":"reviewer","raw_event":{}},value
