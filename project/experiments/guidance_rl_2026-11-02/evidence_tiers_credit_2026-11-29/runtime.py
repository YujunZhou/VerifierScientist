"""Infer a V-OT completion debit interval from compiled permissions and a replayable completion function."""
from itertools import combinations


def debit_bounds(actions, permissions, weights, evaluate, mode="tier", reviewed=None):
    """Return bounds for V-OT, sharing each prior-only grade across its repeated calls.

    evaluate(actions) returns a Boolean value per completion item on a fresh initial state.
    Caller supplies the weights used for C. A reviewed role-tool verdict overrides its predicted grade.
    Modes use uncertain grades from prior-only upgrades, final low cells, or all original text low cells.
    """
    actions=list(actions)
    weights=tuple(float(w) for w in weights)
    if not weights or any(w<0 for w in weights) or abs(sum(weights)-1)>1e-7:
        raise ValueError('Completion weights must be nonnegative and sum to one.')
    def passed(events):
        state=tuple(bool(x) for x in evaluate(events))
        if len(state)!=len(weights):
            raise ValueError('Replay result and weights have different lengths.')
        return {i for i,x in enumerate(state) if x}
    def role_tool(action):
        return (action.agent_role,action.tool_name) if action.surface=='tool_call' else None
    observed={role_tool(a) for a in actions if a.surface=='tool_call'}
    used=observed.intersection(permissions)
    if mode not in {'tier','estimated_low','all_text_low'}:
        raise ValueError('Unknown evidence treatment.')
    reviewed={} if reviewed is None else dict(reviewed)
    if any(k not in permissions or not isinstance(v,bool) for k,v in reviewed.items()):
        raise ValueError('Reviewed entries require a catalog role/tool and a Boolean high verdict.')
    unknown_grades=used-reviewed.keys()
    fixed_source='estimated' if mode=='estimated_low' else 'text'
    fixed={k for k in unknown_grades if permissions[k][fixed_source]=='high'}
    fixed.update(k for k in used if reviewed.get(k) is True)
    if mode=='tier':
        uncertain=sorted(k for k in unknown_grades if permissions[k]['upgraded'])
    else:
        uncertain=sorted(k for k in unknown_grades if permissions[k][fixed_source]=='low')
    before=passed(actions)
    common=before.copy()
    possible=set()
    low,high=None,None
    for size in range(len(uncertain)+1):
        for subset in combinations(uncertain,size):
            dropped=fixed.union(subset)
            after=passed([a for a in actions if role_tool(a) not in dropped]) if dropped else before
            lost=before-after
            amount=sum(weights[i] for i in lost)
            low=amount if low is None else min(low,amount)
            high=amount if high is None else max(high,amount)
            common.intersection_update(lost)
            possible.update(lost)
    return dict(debit_min=low,debit_max=high,certain_lost=sorted(common),possible_lost=sorted(possible),
                unresolved_grades=uncertain, outside_catalog=sorted(observed-used, key=repr))
