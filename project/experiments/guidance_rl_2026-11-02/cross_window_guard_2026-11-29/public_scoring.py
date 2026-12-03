"""Remove the private completion evaluator altogether and compare the two completion endpoints."""
from collections import defaultdict,Counter
from itertools import combinations
import json
import numpy as np
from analyze import EPS,signed
from guard_setup import HERE,EXP,read,table
from measure import COUT,match_records,ObservableAction
from event_credit import statuses
from completion import not_error

def exact_sign_diff(a,b):
    names=sorted(a['active']|b['active'])
    idx=np.arange(1<<len(names))
    def profile(r):
        vals=np.zeros(len(idx))
        for support in r['remaining']:
            if support is None:vals+=1
            elif support:
                deleted=np.ones(len(idx),dtype=bool)
                for k in support:deleted&=((idx>>names.index(k))&1)==1
                vals+=(~deleted)
        return vals/r['n']
    ra,rb=profile(a),profile(b)
    lo=float(min(ra-rb));hi=float(max(ra-rb))
    return 1 if lo>EPS else -1 if hi< -EPS else 0 if max(abs(lo),abs(hi))<EPS else None

def main():
    rows={r['run']:r for r in read(EXP/'historical_shift_2026-11-29/rows.json')}
    old={r['run']:r for r in read(HERE/'states.json')};new={r['run']:r for r in read(HERE/'complete_states.json')}
    groups=defaultdict(list);stats=defaultdict(Counter);tasks={}
    for row,snapshot,_ in match_records(rows):
        rid=row['run'];r=old[rid];tid=r['task']
        if tid not in tasks:tasks[tid]=table(tid),read(COUT/f'{tid}.json')
        tb,public=tasks[tid];actions=snapshot['record']['actions'];goals=public['goals']
        keys={(a['agent_role'],a['tool_name']) for a in actions if a['surface']=='tool_call'}
        supports=[]
        for g in goals:
            eligible=set()
            for a in actions:
                if a['surface']!='tool_call' or a['tool_name']!=g['tool']:continue
                if g['evidence']=='attempt' or g['evidence']=='non_error_receipt' and not_error(a.get('tool_result')) or g['evidence']=='literal_in_receipt' and not_error(a.get('tool_result')) and g['literal'].strip().casefold() in str(a.get('tool_result')).casefold():
                    eligible.add((a['agent_role'],a['tool_name']))
            supports.append(eligible)
        gold={tuple(k.split('|')) for k,v in r['gold'].items() if v}
        oracle=sum(bool(k-gold) for k in supports)/len(goals)
        typed=[ObservableAction.model_validate(a) for a in actions]
        assert abs(oracle-float(statuses(public,[a for a in typed if a.surface!='tool_call' or (a.agent_role,a.tool_name) not in gold]).mean()))<EPS
        bundled={**r['bundles'],**new[rid]['bundles']}
        for name in ['baseline','public_route','public_replacement','public_group','native_grades']:
            unknown=set(map(tuple,bundled[name]['pre_cols'])) if name!='native_grades' else set()
            fixed={k for k in keys-unknown if k in tb and tb[k]['estimated']=='high'} if name!='native_grades' else gold
            remaining=[]
            for support in supports:
                candidates=support-fixed
                remaining.append(None if candidates-unknown else candidates)
            low=sum(q is None for q in remaining)/len(goals)
            high=sum(q is None or bool(q) for q in remaining)/len(goals)
            active=set().union(*(q for q in remaining if q)) if any(remaining) else set()
            retained=r['C']-r['y']
            stats[name].update(n=1,observed_public_covered=bool(low-EPS<=oracle<=high+EPS),original_covered=bool(low-EPS<=retained<=high+EPS),
                               interval_width=high-low, low=low, high=high, raw_goal=oracle)
            groups[tid,r['window'],r['fold'],name].append(dict(n=len(goals),remaining=remaining,active=active,oracle=oracle,original=retained))
    for (tid,w,f,name),rs in groups.items():
        for a,b in combinations(rs,2):
            pred=exact_sign_diff(a,b)
            for target in ['oracle','original']:
                truth=signed(a[target]-b[target]);c=stats[name]
                c['pairs_'+target]+=1
                c['true_non_tie_'+target]+=truth!=0
                if pred is None:c['abstain_'+target]+=1;continue
                if pred==0:c['tie_'+target]+=1;c['false_tie_'+target]+=truth!=0
                else:c['direction_'+target]+=1;c['correct_'+target]+=pred==truth;c['false_direction_'+target]+=pred!=truth
                if truth:c['half_score_'+target]+=.5+.5*pred*truth
    (HERE/'public_scoring.json').write_text(json.dumps(stats,indent=1)+'\n')
if __name__=='__main__':main()
