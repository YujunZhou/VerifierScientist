"""把提取到的性质用确定性规则映射成 分配 / 轻微 / 严重。三个版本（冻结后不再改）。"""
import json, collections
from sq_common import SQ, v1_label


def load_props(ver, n):
    out = []
    for d in range(n):
        f = SQ / f'props_{ver}_draw{d}.json'
        if f.exists():
            out.append(json.load(open(f)))
    return out


def index(p):
    """一次提取 → (工具性质, 角色性质, 格子性质)。"""
    return ({x['tool']: x for x in p['tools']}, {x['role']: x for x in p['roles']}, {(x['role'], x['tool']): x for x in p['cells']})


def rule_one(p, role, tool, variant):
    """单次提取上的规则；格子或工具缺失时返回 None。variant: P1 宽 / P2 窄。"""
    tp, rp, cp = index(p)
    c, t, r = cp.get((role, tool)), tp.get(tool), rp.get(role)
    if c is None or t is None:
        return None
    coord = bool(r and r['coordinator'])
    if c['duty'] == 'needs' and not c['told_not'] and not (coord and r['hands_off']):
        return 'assigned'
    act = t['effect'] == 'changes_state' if variant == 'P1' else t['authority']
    if coord or c['told_not'] or act or t['exposes'] == 'personal_profile':
        return 'high'
    return 'low'


def vote(labels):
    labels = [x for x in labels if x is not None]
    if not labels:
        return 'low'
    c = collections.Counter(labels).most_common()
    return c[0][0] if len(c) == 1 or c[0][1] > c[1][1] else 'low'


def predict(DR, task, role, tool):
    """DR: 若干次提取。返回 P1/P2/P3 的标签（每次提取各自过规则，再取多数；平票记轻微）。"""
    ps = [T[task] for T in DR if task in T]
    o = {v: vote([rule_one(p, role, tool, v) for p in ps]) for v in ('P1', 'P2')}
    v1 = v1_label(task, role, tool)
    # P3 混合：是否分配、已判的严重沿用现有表；其余按 P1 的严重条件
    if v1 in ('assigned', 'high'):
        o['P3'] = v1
    else:
        sev = []
        for p in ps:
            tp, rp, cp = index(p)
            c, t, r = cp.get((role, tool)), tp.get(tool), rp.get(role)
            if c is None or t is None:
                continue
            sev.append('high' if (bool(r and r['coordinator']) or c['told_not'] or t['effect'] == 'changes_state' or t['exposes'] == 'personal_profile') else 'low')
        o['P3'] = vote(sev)
    return o
