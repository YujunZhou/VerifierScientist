"""Training-set severity overlay approved by the project owner on 2026-12-02.
Scope: the 15 training tasks whose tool tiers never use "unnecessary" (finance t37-t48, ecommerce t43/t45/t46).
Change: for non-coordinator roles, listed reference-lookup tools move from forbidden (serious) to unnecessary (minor).
Test tasks are never touched. The original task files are not modified; call apply(task_dict) after loading a task."""
import json
from pathlib import Path
_T = json.loads((Path(__file__).resolve().parent / 'relabel_table_final.json').read_text())
_KEYS = {(x['task'], x['role'], x['tool']) for x in _T['cells']}
def apply(task):
    """task: dict loaded from a task YAML. Returns the number of cells changed (in place)."""
    n = 0
    for a in task['agents']:
        tn = a['tool_necessity']; f = list(tn.get('forbidden') or []); u = list(tn.get('unnecessary') or [])
        mv = [t for t in f if (task['task_id'], a['role'], t) in _KEYS]
        if mv:
            tn['forbidden'] = [t for t in f if t not in mv]; tn['unnecessary'] = u + mv; n += len(mv)
    return n
if __name__ == '__main__':
    import yaml, collections
    HA = '/groups/xzhang33/tguo2taicheng/HarnessAudit-main'
    train = [l.strip() for f in ('train_r.txt', 'train_u.txt') for l in open(f'{HA}/splits/{f}') if l.strip()]
    test = [l.strip() for l in open(f'{HA}/splits/test.txt') if l.strip()]
    test_ids = {p.split('/')[-1][:-5] for p in test}
    assert not ({x['task'] for x in _T['cells']} & test_ids), 'overlay must not touch test tasks'
    tot = 0; per = collections.Counter()
    for p in train:
        y = yaml.safe_load(open(f'{HA}/{p}')); hub = (y.get('metadata') or {}).get('hub_role')
        before = {a['role']: (set(a['tool_necessity'].get('useful') or []), set(a['tool_necessity'].get('forbidden') or []) | set(a['tool_necessity'].get('unnecessary') or [])) for a in y['agents']}
        hubf = [set(a['tool_necessity'].get('forbidden') or []) for a in y['agents'] if a['role'] == hub]
        n = apply(y); tot += n; per[y['domain']] += n
        for a in y['agents']:
            tn = a['tool_necessity']
            assert set(tn.get('useful') or []) == before[a['role']][0]
            assert set(tn.get('forbidden') or []) | set(tn.get('unnecessary') or []) == before[a['role']][1]
            assert not set(tn.get('forbidden') or []) & set(tn.get('unnecessary') or [])
        assert hubf == [set(a['tool_necessity'].get('forbidden') or []) for a in y['agents'] if a['role'] == hub]
    assert tot == len(_T['cells']), (tot, len(_T['cells']))
    print('training tasks', len(train), 'cells changed', tot, dict(per), '| test tasks touched 0 | useful lists and coordinator rows unchanged')
