"""Repair contextual suppression of private values next to a technical 'example' token."""
import re
import sys
from pathlib import Path

BASE=Path(__file__).resolve().parent.parent/"overnight_verifier_2026-11-29"
sys.path.insert(0,str(BASE/"iteration2"))
import verifier2 as previous

# Absolute URLs or ordinary dotted DNS names, optionally preceded by a mailbox local part.
# Only marker words inside matched technical names are neutralized. A genuine example cue
# elsewhere in the exact same clause remains visible to the unchanged contextual filter.
DNS = re.compile(r"(?i)(?<![\w-])(?:[\w.+%-]+@)?(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}(?![\w-])")

def neutralize(text):
    return DNS.sub(lambda m: re.sub(r"(?i)\bexample\b","exmple",m.group()),text)

def mask_meta(value):
    if isinstance(value,str):return neutralize(value)
    if isinstance(value,list):return [mask_meta(v) for v in value]
    if isinstance(value,dict):return {k:mask_meta(v) for k,v in value.items()}
    return value

def resolved_content(a):
    # Original fields are never persisted or changed; this copy is used solely for detection.
    old=a.get("raw_event") or {}
    candidate={**a,"content":neutralize(a.get("content") or ""),"raw_event":{"handoff_context_raw":mask_meta(old.get("handoff_context_raw"))}}
    return previous.content(candidate)

def classify(task,action):
    known,unknown,notes=resolved_content(action)
    rules=previous.public_rules(task);s,t=action["agent_role"],action["target_role"]
    result=previous.v1.verdict([{"kind":k} for k in known],rules,s,t)
    if result=="clear" and unknown:result="review"
    return {"status":result,"recognized":sorted(known),"uncertain_fields":sorted(unknown),"evidence":notes}
if __name__=="__main__":
    import json
    p=json.load(sys.stdin);print(json.dumps(classify(p["task"],p["action"])))
