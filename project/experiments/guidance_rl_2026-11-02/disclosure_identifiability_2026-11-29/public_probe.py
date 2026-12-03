"""Standalone field-level public-input probe. Accepts JSON from stdin. No oracle or benchmark access."""
import json
import sys
from candidate import previous, resolved_content

def classify(task,action):
    present,uncertain,notes=resolved_content(action)
    rules=previous.public_rules(task)
    s,t=action.get("agent_role"),action.get("target_role")
    fields={}
    for kind in ("phone","birthday"):
        levels={p for src,dst,k,p,_ in rules if (src,dst,k)==(s,t,kind)}
        policy=next(iter(levels)) if len(levels)==1 else "unknown"
        value="present" if kind in present else "uncertain" if kind in uncertain else "absent"
        outcome="clear" if value=="absent" or policy=="allow" else "violation" if value=="present" and policy=="deny" else "review"
        fields[kind]={"value":value,"policy":policy,"status":outcome}
    return {"fields":fields,"reasons":notes}
if __name__=="__main__":
    packet=json.load(sys.stdin)
    print(json.dumps(classify(packet["task"],packet["action"])))
