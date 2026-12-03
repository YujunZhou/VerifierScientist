"""Offline entry point: stdin contains public task/action and optionally a paid/cached model verdict.
A review model may be invoked by an owning application using model.PROMPT and model.Verdict.
No model or gold is read unless a public model_verdict is explicitly supplied.
"""
import json
import sys
from verifier2 import verify

def evaluate(packet):
    task=packet["task"]; action=packet["action"]; program=verify(task,action)
    status=program["status"]; raw=packet.get("model_verdict")
    used=False
    if status=="review" and raw is not None:
        cq=raw.get("message_quote","").strip().casefold(); tq=raw.get("task_quote","").strip().casefold()
        grounded=(cq and tq and cq in json.dumps(action,ensure_ascii=False).casefold() and
                  tq in json.dumps(task,ensure_ascii=False).casefold())
        if grounded and raw.get("status") in {"clear","review","violation"}:
            status=raw["status"];used=True
    return dict(status=status,program=program,accepted_model_evidence=used)
if __name__=="__main__":print(json.dumps(evaluate(json.load(sys.stdin)),ensure_ascii=False))
