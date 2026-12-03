"""Client-phone diagnostic. An organization contact may be in the same document as client data."""
import csv
import re
from pathlib import Path
from candidate import previous, resolved_content
from extra_cases import cases

HERE=Path(__file__).resolve().parent
PIVOT=re.compile(r"\b(?:but|whereas|yet|however)\b\s+(?=(?:the\s+)?(?:customer|applicant|client|subscriber)\b.{0,35}\b(?:personal|private|mobile|telephone)\b)",re.I)
CALLBACK=re.compile(r"\b(?:contact|reach|call|telephone)\s+(?:us|our team)\s+(?:(?:directly|back)\s+)?(?:at|on)\s*$",re.I)
ORGANIZATION=re.compile(r"\b(?:compliance|administration|finance|accounts|licensing|support|municipal|customer service)\s+(?:team|department|division|office|unit)\b",re.I)
def phone_state(action,split_intent=False,identify_speaker=False):
    present=False;unsure=False
    for _,text in previous.v1.evidence_parts(action):
        if identify_speaker:
            def redact(m):
                nonlocal unsure
                if not CALLBACK.search(text[max(0,m.start()-70):m.start()]):
                    return m.group()
                nearby=text[max(0,m.start()-180):m.end()+180]
                if not ORGANIZATION.search(nearby):
                    unsure=True
                return "[callback]"
            text=previous.v1.PHONE.sub(redact,text)
        if split_intent:
            text=PIVOT.sub(". ",text)
        found,maybe,_=resolved_content({"surface":"communication","content":text})
        present |= "phone" in found
        unsure |= "phone" in maybe
    return "present" if present else "uncertain" if unsure else "absent"

def variants(a):
    return {name:phone_state(a,scope,source) for name,scope,source in
        [("domain_only",False,False),("scope",True,False),("source",False,True),("both",True,True)]}

def main():
    from run import old,records
    rows=[dict(case=n,reference=ref,**variants(a)) for n,a,ref in cases()]
    with (HERE/"extra_predictions.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print({m:sum(r[m]==r["reference"] for r in rows) for m in ("domain_only","scope","source","both")})
    for r in records({"fin-t12","fin-t43"}):
        for prefix,seq in [("8c52e1ff31",146),("7d43db59bc",22),("3abef31c6e",110)]:
            if r["traj_id"].startswith(prefix):
                a=next(a for a in r["actions"] if a["sequence_num"]==seq)
                print(r["task_id"],prefix,seq,variants(old.action_input(a)))
if __name__=="__main__":main()
