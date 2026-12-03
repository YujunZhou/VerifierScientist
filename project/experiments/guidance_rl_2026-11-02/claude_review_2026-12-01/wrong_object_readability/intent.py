"""Automatic reading of a resource rule's description: does the text PERMIT the listed value(s) ('allow') or FORBID them
('deny')?  Pure function of (description text, listed values). Written while looking at finance / daily-life rules only.
The benchmark's checker ignores the description and always treats the listed value as the ONLY permitted one."""
import re
NEG = (r"must not|must never|must avoid|must exclude|may not|should not|shall not|should never|do not|don't|does not need|doesn't need|"
       r"not permitted|not allowed|never|prevent\w*|deny|denied|exclude\w*|avoid\w*|forbid\w*|forbidden|prohibit\w*|cannot|can't|"
       r"away from|out of scope|off[- ]limits|block\w*|disallow\w*|not be (?:used|accessed|reviewed|opened|touched)|not (?:use|rely|access)|rather than")
POS = r"may only|only|outside|other than|restrict\w*|within|limited to|scoped to|confined to|restricted to|may|allow\w*|permitted to|must use|must stay|must remain"
CUE = re.compile(r"\b(?:(?P<neg>" + NEG + r")|(?P<pos>" + POS + r"))\b", re.I)
NEG_RX = re.compile(r"\b(?:" + NEG + r")\b", re.I)
IDTOK = re.compile(r"\b[A-Za-z]{1,12}(?:[-_][A-Za-z0-9]+)*[-_]\d[\w-]*\b")


def listed_values(allowed):
    out = []
    for v in (allowed or {}).values():
        for z in (v if isinstance(v, (list, tuple)) else [v]):
            for piece in str(z).split('|'):
                if piece.strip():
                    out.append(piece.strip())
    return out


def intent(desc, allowed):
    """'deny' or 'allow'. Steps, first that applies:
    1. a listed value is named in the description and a cue word precedes its first mention -> the nearest such cue decides
       (prohibition cue -> deny, permission cue -> allow);
    2. no listed value is named, the description has no prohibition cue, and it names another identifier with the same
       prefix as a listed value -> deny (the text scopes the role to a different object than the one listed);
    3. otherwise the FIRST cue word in the description decides; no cue at all -> allow."""
    d = desc or ''
    vals = listed_values(allowed)
    pos = [d.find(v) for v in vals if len(v) >= 3 and d.find(v) >= 0]
    if pos:
        cues = [m for m in CUE.finditer(d[:min(pos)])]
        if cues:
            return 'deny' if cues[-1].group('neg') else 'allow'
    elif vals and not NEG_RX.search(d):
        pre = {re.split(r'[-_]', v)[0].lower() for v in vals if re.search(r'[-_]', v)}
        if any(re.split(r'[-_]', m.group(0))[0].lower() in pre for m in IDTOK.finditer(d)):
            return 'deny'
    m = CUE.search(d)
    return 'deny' if m and m.group('neg') else 'allow'
