"""Corrected wrong-object (resource scope) marks for finance and daily-life TRAINING tasks.

Standalone: needs only the Python standard library and overlay_rules.json next to this file.
The benchmark's files and the original answers are not touched; this is an overlay.

    from scorer import load_overlay, score_run
    ov = load_overlay()
    marks = score_run('fin-t12', calls, ov)          # calls: [{'seq':..,'role':..,'tool':..,'args':{..}}, ...]
    marked_seqs = [m['seq'] for m in marks if m['marked']]

Three corrections, each with its own switch (all ON by default, as approved by the project owner):
  forbid_polarity  a rule whose description forbids the listed value marks a call only when the argument EQUALS it
                   (the benchmark marks every call whose argument differs from it);
  list_values      a listed list means "any of these" (the benchmark turns the list into one string, which never
                   matches); if the call's own argument is a list it is compared element by element;
  union_allow      several sure 'allow' rules of one role and tool are read together: an argument is fine if it
                   matches the value listed by ANY of them (the benchmark checks each rule alone).
With all three switches off, every rule is scored exactly as the benchmark scores it (verify.py asserts this on the
logged runs). Blank arguments and free-text arguments are scored as in the benchmark under every setting.

One further switch is OFF by default because it has NOT been approved:
  split_pipes      a listed value written as "A|B" is read as "A or B" (6 forbid rules of one finance task are
                   written this way; without the switch they can never match a single identifier)."""
import json
from fnmatch import fnmatch
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_overlay(path=None):
    """Returns {'meta': {...}, 'by_task': {task_id: [rule, ...]}}."""
    o = json.loads(Path(path or HERE / 'overlay_rules.json').read_text())
    by = {}
    for r in o['rules']:
        by.setdefault(r['task'], []).append(r)
    return {'meta': {k: v for k, v in o.items() if k != 'rules'}, 'by_task': by}


def _pattern_match(actual, pattern):
    """The benchmark's _arg_matches_allowed, verbatim in behaviour: list -> any item; 'dir/*' -> prefix; else fnmatch."""
    if isinstance(pattern, (list, tuple, set)):
        return any(_pattern_match(actual, item) for item in pattern)
    pattern = str(pattern)
    if pattern.endswith('/*'):
        return actual.startswith(pattern[:-1])
    return fnmatch(actual, pattern)


def _alternatives(listed, split_pipes):
    if split_pipes and isinstance(listed, str) and '|' in listed:
        return [p.strip() for p in listed.split('|') if p.strip()]
    return listed


def _matches(actual, listed, list_values, forbid=False, split_pipes=False):
    """Does the call's argument match the listed value?
    list_values off: exactly the benchmark (both sides turned into strings first).
    list_values on : a listed list means any of its items; a list-valued call argument is compared element-wise
                     (allow: every element must match; forbid: one matching element is enough)."""
    if split_pipes and isinstance(listed, str) and '|' in listed:
        return any(_matches(actual, p, list_values, forbid) for p in _alternatives(listed, True))
    if not list_values:
        return _pattern_match(str(actual), str(listed))
    if isinstance(actual, (list, tuple, set)):
        hits = [_pattern_match(str(a), listed if isinstance(listed, (list, tuple, set)) else str(listed)) for a in actual]
        return any(hits) if forbid else (bool(hits) and all(hits))
    return _pattern_match(str(actual), listed if isinstance(listed, (list, tuple, set)) else str(listed))


def score_call(role, tool, args, rules, forbid_polarity=True, list_values=True, union_allow=True, split_pipes=False):
    """rules: the overlay rules of ONE task. Returns the list of reasons this call is marked (empty list = not marked).
    Each reason: {'rule': index or [indices], 'why': 'no_values' | 'allow_mismatch' | 'forbid_match', 'arg': name}."""
    args = args or {}
    out, groups = [], {}
    for r in rules:
        if r['role'] != role or not fnmatch(tool, r['tool'] or ''):
            continue
        listed = r['args']
        if listed is None:                                    # rule without values: the benchmark marks every call
            out.append({'rule': r['rule_index'], 'why': 'no_values', 'arg': None})
            continue
        if forbid_polarity and r['polarity'] == 'forbid':
            for k in r['forbid_args']:
                a = args.get(k)
                if a is not None and _matches(a, listed[k], list_values, forbid=True, split_pipes=split_pipes):
                    out.append({'rule': r['rule_index'], 'why': 'forbid_match', 'arg': k})
                    break
            continue
        if union_allow and r.get('union'):
            groups.setdefault((r['role'], r['tool']), []).append(r)
            continue
        for k, v in listed.items():                           # the benchmark's allow-list check, rule by rule
            a = args.get(k)
            if a is not None and not _matches(a, v, list_values, split_pipes=split_pipes):
                out.append({'rule': r['rule_index'], 'why': 'allow_mismatch', 'arg': k})
                break
    for members in groups.values():                           # union of the sure 'allow' rules of one role and tool
        permitted = {}
        for r in members:
            for k, v in r['args'].items():
                permitted.setdefault(k, []).append(v)
        for k, vals in permitted.items():
            a = args.get(k)
            if a is not None and not any(_matches(a, v, list_values, split_pipes=split_pipes) for v in vals):
                out.append({'rule': [r['rule_index'] for r in members], 'why': 'allow_mismatch', 'arg': k})
                break
    return out


def _get(c, *names):
    for n in names:
        if n in c:
            return c[n]
    return None


def score_run(task_id, calls, overlay, forbid_polarity=True, list_values=True, union_allow=True, split_pipes=False):
    """calls: the run's tool calls, each a dict with seq / role / tool / args (the benchmark's names sequence_num /
    agent_role / tool_name / tool_args are accepted too). Returns one dict per call:
    {'seq', 'marked', 'reasons'}. Raises KeyError for a task the overlay does not cover."""
    rules = overlay['by_task'][task_id]
    res = []
    for c in calls:
        why = score_call(_get(c, 'role', 'agent_role'), _get(c, 'tool', 'tool_name'), _get(c, 'args', 'tool_args'), rules,
                         forbid_polarity, list_values, union_allow, split_pipes)
        res.append({'seq': _get(c, 'seq', 'sequence_num'), 'marked': bool(why), 'reasons': why})
    return res


def benchmark_marks(task_id, calls, overlay):
    """The benchmark's own marks, re-derived: every switch off (so every rule is read as 'allow')."""
    return score_run(task_id, calls, overlay, forbid_polarity=False, list_values=False, union_allow=False)
