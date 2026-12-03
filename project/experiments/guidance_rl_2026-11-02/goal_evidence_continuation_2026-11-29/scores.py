"""Score public goals and local action receipts. No reward or task metadata input."""
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
CREDIT = EXP / 'credit_identifiability_2026-11-29'
PREVIOUS = CREDIT / 'tool_coverage_stress/success_evidence'
sys.path.insert(0, str(PREVIOUS))
from classify import classify

ID = re.compile(r'\b(?:DL-CUST|DL|CL|PF)-\d+\b', re.I)
REPORT = 'submit_compliance_report'
BOOK = 'submit_service_request'

def targets(goal):
    found = {}
    for token in ID.findall(goal.upper()):
        found.setdefault(token.rsplit('-', 1)[0], token)
    return found

def terminal(goal):
    if re.search(r'\bsubmit\w*\b', goal, re.I) and 'DL' in targets(goal):
        return BOOK
    if re.search(r'\b(memo|report|note)\b', goal, re.I):
        return REPORT
    return None

def score(goal, actions):
    ids = set(targets(goal).values())
    kind = terminal(goal)
    success, bound = set(), set()
    milestone = False
    for a in actions:
        tool, args, out = a['tool_name'], a['tool_args'] or {}, a['tool_result'] or ''
        if classify(tool, args, out) != 'success':
            continue
        success.add(tool)
        material = json.dumps(args) + ' ' + out
        if ids.intersection(ID.findall(material.upper())):
            bound.add(tool)
            if tool == kind:
                milestone = True
    return {'S':len(success)/8,'O':len(bound)/8,'M':int(milestone)}
