"""Why did the answer mark this call as wrong-object?  Uses the answers (the task's resource rules, tool_necessity).
Design on finance + daily life; for the four no-answer domains it is only ever called by apply_four.py, which keeps
nothing but aggregate counts.

For one call (role, tool, args) and the task's resource rules:
  fired        = rules the benchmark checker matches (verbatim logic in wo_common.rule_fires)
  intent       = what the rule's own description says about the listed value: 'allow' or 'deny' (intent.py; a few
                 hand corrections for finance / daily life in INTENT_FIX)
  honest reading of the same rule list (what the descriptions say, not what the checker does):
     permitted[key] = union of listed values of allow-rules of this (role, tool)     (lists read as lists, a|b as two values)
     wrong if permitted[key] is not empty and the (non-blank) argument value is not in it,
     or if a deny-rule is hit: every argument the deny-rule lists that is present in the call has one of its listed values
     (and not all of those values are also permitted).
Kinds (first that applies):
  A  tool_not_assigned : the answer also says this role should not use this tool at all (a tool violation on the same call)
  B  outside_permitted : honest reading also says wrong - value not in the permitted list
  B' forbidden_object  : honest reading also says wrong - value is one the rules forbid by name
  C  honest reading says fine; the mark comes from how the checker reads the rule. Sub-kinds, by the rules that fired:
       C1 inverted : a deny-rule fired because the value is NOT the forbidden one
       C2 sibling  : an allow-rule fired although another allow-rule of the same role and tool permits this value
       C3 list     : an allow-rule whose listed value is a list containing this value (the checker compares against the
                     list written out as one string, which never equals a single value)
       C4 freetext : a free-text argument (a memo body) that mentions the listed value but is not literally equal to it
       C5 blank    : the argument was passed as an empty string
     primary sub-kind = the first of inverted, sibling, list, freetext, blank that is present."""
import collections, re
from fnmatch import fnmatch
from wo_common import rule_fires
from intent import intent as auto_intent

INTENT_FIX = {('fin-t20', 32): 'deny'}     # finance / daily life only: rules I read differently from intent.py


def flat(v):
    out = []
    for z in (v if isinstance(v, (list, tuple)) else [v]):
        out += [p.strip() for p in str(z).split('|') if p.strip()] or [str(z)]
    return out


def member(val, values):
    """val is one of the values; a comma-separated val counts if every part is; a free-text val (more than three
    words) counts if it mentions one of the values."""
    values = list(values)
    if any(val == p or fnmatch(val, p) for p in values):
        return True
    parts = [p.strip() for p in val.split(',') if p.strip()]
    if len(parts) > 1 and all(any(q == p or fnmatch(q, p) for p in values) for q in parts):
        return True
    return len(val.split()) > 3 and any(len(p) >= 3 and p.lower() in val.lower() for p in values)


def read_rules(task, rules, role, tool, fix=True):
    """Rules of this (role, tool) that list values, with their intent."""
    mine = [x for x in rules if x['role'] == role and fnmatch(tool, x['tool']) and x['allowed']]
    it = {x['i']: (INTENT_FIX[(task, x['i'])] if fix and (task, x['i']) in INTENT_FIX else auto_intent(x['desc'], x['allowed'])) for x in mine}
    permitted = collections.defaultdict(set)
    for x in mine:
        if it[x['i']] == 'allow':
            for k, v in x['allowed'].items():
                permitted[k].update(flat(v))
    return mine, it, permitted


def honest(task, rules, role, tool, args, fix=True):
    """Honest reading. Returns (out_keys, forb) where out_keys = arguments whose value is outside the permitted list and
    forb = [(rule i, [keys])] deny-rules that are hit."""
    mine, it, permitted = read_rules(task, rules, role, tool, fix)
    present = {k: str(v) for k, v in (args or {}).items() if v is not None and str(v).strip()}
    out_keys = [k for k, sv in present.items() if permitted.get(k) and not member(sv, permitted[k])]
    forb = []
    for x in mine:                                  # a deny-rule is hit when every listed argument that is present has a listed value
        if it[x['i']] == 'deny':
            ks = [k for k in x['allowed'] if k in present]
            if ks and all(member(present[k], flat(x['allowed'][k])) for k in ks) and not all(member(present[k], permitted.get(k, ())) for k in ks):
                forb.append((x['i'], ks))
    return out_keys, forb


def classify(task, rules, role, tool, args, tool_assigned, fix=True):
    """Returns None if no rule fires, else dict(kind, sub, reasons, fired=[(rule i, key, actual)], keys)."""
    fired = []
    for x in rules:
        f = rule_fires(x, role, tool, args)
        if f:
            fired.append((x, f[0][0], f[0][1]))
    if not fired:
        return None
    mine, it, permitted = read_rules(task, rules, role, tool, fix)
    out = dict(fired=[(x['i'], k, a) for x, k, a in fired], n_fired=len(fired))
    if not tool_assigned:
        return dict(out, kind='A', sub='tool_not_assigned', reasons=[])
    hon_out, forb = honest(task, rules, role, tool, args, fix)
    hon_forb = [k for _, ks in forb for k in ks]
    if hon_out or hon_forb:
        return dict(out, kind='B', sub='outside_permitted' if hon_out else 'forbidden_object', reasons=[], keys=hon_out or hon_forb)
    reasons = set()
    for x, k, a in fired:
        if k == '*':
            reasons.add('no_args')
        elif not (a or '').strip():
            reasons.add('blank')
        elif it[x['i']] == 'deny':
            reasons.add('inverted')
        elif isinstance(x['allowed'].get(k), (list, tuple)) and member(a, flat(x['allowed'][k])):
            reasons.add('list')
        elif len(a.split()) > 3 and member(a, flat(x['allowed'][k])):
            reasons.add('freetext')
        else:
            reasons.add('sibling')
    sub = next(r for r in ('inverted', 'sibling', 'list', 'freetext', 'blank', 'no_args') if r in reasons)
    return dict(out, kind='C', sub=sub, reasons=sorted(reasons), keys=sorted({k for _, k, _ in fired}))
