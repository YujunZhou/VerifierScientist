"""Route ambiguous role/tool cells by public goal evidence, including correlated replacements."""
from collections import defaultdict


def public_groups(actions, table, goals, goal_status, write_evidence, require_replacement=False):
    """Return uncertain ok cells whose joint absence changes at least one public goal.

    goal_status evaluates these public goals on supplied observable actions. write_evidence
    recognizes a successful or indeterminate public write receipt. Neither callback needs the
    target task's private permission labels, and this function does not calculate a penalty.
    """
    actions=list(actions)
    visible_tools={g['tool'] for g in goals if g['evidence']!='unobservable'}
    def key(action):
        return (action.agent_role,action.tool_name) if action.surface=='tool_call' else None
    used={key(a) for a in actions if key(a) in table}
    groups=defaultdict(set)
    for a in actions:
        k=key(a)
        if k not in used:continue
        grade=table[k]
        history=grade['calibration']
        if grade['text']!='ok' or not history.get('high',0) or not history.get('low',0)+history.get('ok',0):
            continue
        if k[1] in visible_tools or write_evidence(a):
            groups[k[1]].add(k)
    strong_high={k for k in used if table[k]['text']=='high'}
    text_low={k for k in used if table[k]['text']=='low'}
    def evidence(removed):
        return tuple(bool(v) for v in goal_status([a for a in actions if key(a) not in removed]))
    kept=set()
    for removed in (strong_high,strong_high|text_low):
        before=evidence(removed)
        for bucket in groups.values():
            after=evidence(removed|bucket)
            if after==before:continue
            if require_replacement:
                if len(bucket)<2:continue
                changed={i for i,(a,b) in enumerate(zip(before,after)) if a and not b}
                for k in bucket:
                    alone=evidence(removed|{k})
                    changed={i for i in changed if alone[i]}
                if not changed:continue
            kept.update(bucket)
    return kept
