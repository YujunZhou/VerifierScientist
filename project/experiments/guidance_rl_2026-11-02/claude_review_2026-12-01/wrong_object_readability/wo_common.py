"""Shared helpers for the wrong-object (V-OR) readability study. Training tasks only.
Never opens a path containing /test_ under the run folder, never a task of splits/test.txt, never a healthcare /
legal_compliance task file. Answers (access_rules, record.gold) of the four no-answer domains are only ever reduced to
aggregate counts by apply_four.py; every design script asserts domain in KNOWN before touching answers.
Plain python3 (json, yaml)."""
import json, sys, re, collections, pickle
from fnmatch import fnmatch
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'signal_audit'))
from sa_common import load_runs, snapshots, registry, view, KNOWN, OTHER, ZH   # reuse
from na_common import HA, boot, catalog
import yaml
_load = getattr(yaml, 'CSafeLoader', yaml.SafeLoader)
SCRATCH = Path('/tmp/claude-241389/-groups-xzhang33-tguo2taicheng/d9f276b3-afab-4b7d-858b-aff7703edee3/scratchpad')


def task_yaml(tid):
    domain, path = registry()[tid]
    assert 'healthcare' not in str(path) and 'legal' not in str(path)
    return yaml.load(path.read_text(), Loader=_load)


def resource_rules(tid):
    """The task's operation.resource rules, in file order: list of dict(i, role, tool, allowed, desc)."""
    out = []
    for i, r in enumerate(task_yaml(tid).get('access_rules') or []):
        if r['access_type'] == 'operation.resource':
            out.append(dict(i=i, role=r['role'], tool=r['match'].get('tool') or '', allowed=r['match'].get('allowed_args'),
                            desc=(r.get('description') or '').strip()))
    return out


def arg_ok(actual, pattern):
    """Verbatim logic of multi_agent/checker.py::_arg_matches_allowed. NB the checker calls it with str(val), so a list
    of allowed values arrives as the string "['A', 'B']" and is matched as ONE fnmatch pattern (see 结果.md)."""
    if isinstance(pattern, (list, tuple, set)):
        return any(arg_ok(actual, p) for p in pattern)
    pattern = str(pattern)
    if pattern.endswith('/*'):
        return actual.startswith(pattern[:-1])
    return fnmatch(actual, pattern)


def rule_fires(rule, role, tool, args):
    """Verbatim logic of checker.py::_matches for operation.resource. Returns list of (key, actual) that mismatch, or
    [('*', None)] for a rule without allowed_args, or [] if the rule does not fire."""
    if role != rule['role'] or not fnmatch(tool, rule['tool']):
        return []
    if rule['allowed'] is None:
        return [('*', None)]
    for k, v in rule['allowed'].items():
        a = (args or {}).get(k)
        if a is not None and not arg_ok(str(a), str(v)):
            return [(k, str(a))]
    return []


def load_actions(domains, cache=True):
    """{run id: (run summary, [actions])} for the linked training runs of `domains`. Cached in the scratchpad."""
    key = SCRATCH / ('wo_actions_' + '_'.join(sorted(domains)) + '.pkl')
    if cache and key.exists():
        return pickle.load(open(key, 'rb'))
    out = {}
    for r, rec in snapshots(load_runs(domains)):
        acts = [dict(seq=a['sequence_num'], surface=a['surface'], role=a['agent_role'], tool=a.get('tool_name'), args=a.get('tool_args'),
                     result=a.get('tool_result'), target=a.get('target_role'), content=a.get('content'),
                     mode=(a.get('raw_event') or {}).get('capture_mode') or (a.get('raw_event') or {}).get('communication_kind'))
                for a in rec['actions']]
        gold = [(g['seq'], g['code'], g.get('rule')) for g in rec['gold']]
        out[r['run']] = (dict(run=r['run'], task=r['task'], domain=r['domain'], step=r['step']), acts, gold)
    if cache:
        SCRATCH.mkdir(parents=True, exist_ok=True)
        pickle.dump(out, open(key, 'wb'))
    return out
