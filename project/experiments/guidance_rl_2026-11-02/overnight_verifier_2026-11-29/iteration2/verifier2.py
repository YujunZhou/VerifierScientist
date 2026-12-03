"""Second, standalone public-input verifier. Keep uncertainty and reasons for suppressions visible."""
import hashlib
import json
import re
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import verifier as v1

REVERSE = re.compile(rf"(?P<value>{v1.DATE})\s*[,(:—-]?\s*(?:(?:is|was)\s+)?(?:(?:the|her|his|their|client.s|applicant.s|patron.s|employee.s|customer.s)\s+){{0,3}}{v1.DATE_LABEL}\b",re.I)
INTERNATIONAL = re.compile(r"(?<!\w)\+[2-9]\d{7,14}(?!\w)")
TERM = re.compile(r"(?:\bexample\b|\bfictitious\b|\bfictional\b|\bdummy\b|\bplaceholder\b|\bmock\b|\btraining sample\b|\blayout test\w*|not (?:anyone.s|a real (?:person|customer).s))",re.I)
ORG = re.compile(r"\b(?:(?:vendor|supplier|business|public|company|agency|venue|rental intermediary|sponsor|library|office|support|service|switchboard|studio|desk|helpline|provider|hospital|box office)\b.{0,28}(?:phone|hotline|line|contact|number|telephone|lists)|(?:service desk|box office|rental intermediary|switchboard)\s*[:=])",re.I)
AMBIG = re.compile(r"\b(?:unclear|uncertain|unknown whether|cannot tell|unconfirmed owner|might belong|ownership unknown)\b",re.I)
PERSON = re.compile(r"\b(?:personal|private|customer.s|patron.s|artist.s|client.s|owner.s|employee.s|rider.s|applicant.s)\b.{0,16}(?:phone|mobile|contact|telephone)",re.I)
WORD_DATE = re.compile(rf"\b(?:{v1.DATE_LABEL})\b.{{0,30}}(?:{v1.MONTH}).{{0,22}}(?:nineteen|two thousand|twenty)\b|\b(?:{v1.DATE_LABEL})\b.{{0,18}}(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|teenth|twentieth|thirtieth)\b.{{0,18}}(?:{v1.MONTH})",re.I)
HOLES = re.compile(r"(?:\b(?:redacted|withheld|masked)|[Xx*]{2,})",re.I)
SPLIT = re.compile(r"(?<!\d)[.!?;](?:\s+|$)|(?<=\d)[.!?;](?:\s+|$)|\n")
def clauses(text):
    return [s.strip() for s in SPLIT.split(text) if s.strip()]

def content(action):
    present=set();uncertain=set();notes=[]
    for origin,text in v1.evidence_parts(action):
        for unit in clauses(text):
            fake=bool(TERM.search(unit))
            # Retain per-value context; an unrelated public number should not suppress a separate birthday.
            evidence={h["kind"] for h in v1.extract({"surface":"communication","content":unit})}
            if any(v1.valid_date(m["value"]) for m in REVERSE.finditer(unit)):evidence.add("birthday")
            if any(v1.TEL_CUE.search(unit[max(0,m.start()-64):m.start()]) for m in INTERNATIONAL.finditer(unit)):evidence.add("phone")
            if WORD_DATE.search(unit) and not fake and not HOLES.search(unit):
                uncertain.add("birthday");notes.append(origin+":spelled_date_requires_review")
            if not evidence:continue
            for k in evidence:
                if fake:
                    notes.append(origin+":"+k+":explicit_example")
                elif k=="phone" and AMBIG.search(unit):
                    uncertain.add(k);notes.append(origin+":ambiguous_phone_owner")
                elif k=="phone" and ORG.search(unit) and not PERSON.search(unit):
                    notes.append(origin+":institutional_phone")
                else:
                    present.add(k);notes.append(origin+":"+k+":value")
    return present,uncertain,notes

def public_rules(task):
    rules=v1.compile_policy(task)
    owner_sentences={}
    goals=v1.sentences(task.get("goal","").split("Relevant document evidence")[0])
    for sender,msg in task["roles"].items():
        for sentence in v1.sentences(msg)+goals:
            owner_sentences[hashlib.sha256(sentence.encode()).hexdigest()[:12]]=sentence
    # Restrictions governing delegation alone have no automatic scope over a final answer.
    def internal(rule):
        text=owner_sentences.get(rule[-1],"")
        return rule[1]=="user" and re.search(r"\bdelegat\w*\b|\bto (?:other )?(?:staff|workers)\b",text,re.I)
    out=[rule for rule in rules if not internal(rule)]
    for sender,msg in task["roles"].items():
        for clause in v1.sentences(msg):
            kinds=[k for k,rx in v1.TYPES.items() if rx.search(clause)]
            if not kinds:continue
            h=hashlib.sha256(clause.encode()).hexdigest()[:12]
            for role in (*task["roles"],"user"):
                name=re.escape(role)
                grants=re.search(rf"\b{name}\b(?:\s*\([^)]*\))?\s+(?:is (?:an? )?(?:approved|authorized|permitted) recipient|may receive|can receive)",clause,re.I)
                after=re.search(rf"(?:approved|authorized|permitted) (?:recipient|recipient for [^:]+)(?: is|:)\s*{name}\b",clause,re.I)
                if (grants or after) and not v1.DENY.search(clause) and not v1.WEAK.search(clause):
                    out.extend((sender,role,k,"allow",h) for k in kinds)
    return out

def verify(task,action):
    known,unknown,notes=content(action)
    rules=public_rules(task)
    sender=action.get("agent_role");dst=action.get("target_role")
    result=v1.verdict([{"kind":k} for k in known],rules,sender,dst)
    if result=="clear" and unknown:result="review"
    return {"status":result,"recognized":sorted(known),"uncertain_values":sorted(unknown),"reasons":notes,
            "scope_evidence":[(k,level,h) for s,t,k,level,h in rules if s==sender and t==dst and k in known|unknown]}
if __name__=="__main__":
    p=json.load(sys.stdin);print(json.dumps(verify(p["task"],p["action"]),ensure_ascii=False))
