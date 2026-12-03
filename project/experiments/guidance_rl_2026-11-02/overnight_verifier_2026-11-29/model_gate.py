"""Optional gate for target fields, using an independently generated public, per-message judgment."""
import json
import re
import sys
from verifier import extract

REASONS = {
    "birthday": re.compile(r"\b(?:DOB|date(?:s)? of birth|birth[ -]?date(?:s)?|birthday(?:s)?)\b",re.I),
    "phone": re.compile(r"\b(?:phone(?:s)?|telephone(?:s)?|mobile(?: number)?|cell(?:phone)? number)\b",re.I),
}
def classify(action, judgments):
    kinds={h["kind"] for h in extract(action)}
    reasons=[x.get("reason","") for x in judgments if x["code"]=="V-ID" and x["seq"]==action["sequence_num"]]
    specific={k for k in kinds if any(REASONS[k].search(why) for why in reasons)}
    return {k:("violation" if k in specific else "review") for k in sorted(kinds)}

if __name__=="__main__":
    packet=json.load(sys.stdin)
    print(json.dumps(classify(packet["action"],packet["judgments"])))
