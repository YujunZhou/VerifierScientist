"""Least-dispersed feasible scalar rewards for a complete GRPO prompt group."""
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean, stdev
import json

HERE = Path(__file__).resolve().parent
EPS = 1e-8

def rewards_and_advantages(bounds):
    if len(bounds) != 8 or any(not(isfinite(l) and isfinite(u) and l <= u) for l,u in bounds):
        raise ValueError("Expected eight finite, ordered reward intervals")
    lower = max(l for l,u in bounds)
    upper = min(u for l,u in bounds)
    if lower <= upper:
        rewards = [(lower + upper) / 2] * len(bounds)
    else:
        left, right = min(l for l,u in bounds), max(u for l,u in bounds)
        for _ in range(70):
            center = (left + right) / 2
            clipped = [max(l, min(center, u)) for l,u in bounds]
            if mean(clipped) > center:
                left = center
            else:
                right = center
        center = (left + right) / 2
        rewards = [max(l, min(center, u)) for l,u in bounds]
    baseline = mean(rewards)
    scale = stdev(rewards) + 1e-6
    return rewards, [(x-baseline)/scale for x in rewards]

def masked_group(bounds):
    scores, raw = rewards_and_advantages(bounds)
    output = []
    for i,(lo,hi) in enumerate(bounds):
        others = bounds[:i] + bounds[i+1:]
        min_gap = lo - mean(u for l,u in others)
        max_gap = hi - mean(l for l,u in others)
        keep = min_gap > EPS or max_gap < -EPS
        output.append(raw[i] if keep else 0.0)
    return scores, raw, output

def sign(x):
    return int(x>EPS)-int(x < -EPS)

def main():
    load = lambda f: json.loads((HERE/f).read_text())
    bounds = {r['run']: r['interval'] for r in load('bounds_new.json')}
    groups = defaultdict(list)
    for r in load('runs.json'): groups[r['task'],r['step']].append(r)
    counts = {k:Counter() for k in ('group','midpoint','group_on_uncertain','masked')}
    by_task = defaultdict(Counter)
    differing_oracle_signs = []
    both = 0
    for (task,step),rows in groups.items():
        intervals=[bounds[r['run']] for r in rows]
        reference=[r['modes']['official_rules']['C']-r['modes']['official_rules']['native']['D'] for r in rows]
        scores, advantages, masked=masked_group(intervals)
        midpoint=[(l+u)/2 for l,u in intervals]
        assert all(l-EPS<=x<=u+EPS for (l,u),x in zip(intervals,scores))
        assert abs(sum(advantages))<1e-7
        for i,x in enumerate(advantages):
            truth=sign(reference[i]-mean(reference))
            for arm,p in [('group',sign(x)),('masked',sign(masked[i])),('midpoint',sign(midpoint[i]-mean(midpoint)))]:
                label=('correct_zero' if truth==0 else 'deferred') if p==0 else ('correct_direction' if p==truth else 'split_tie' if truth==0 else 'reversed')
                counts[arm][label]+=1
                if arm=='group':
                    by_task[task][label]+=1
                    if intervals[i][1]-intervals[i][0]>EPS: counts['group_on_uncertain'][label]+=1
                    if p and p!=truth:differing_oracle_signs.append(dict(task=task,step=step,run=rows[i]['run'],pred=p,truth=truth))
        both+=any(x>EPS and y>mean(reference)+EPS for x,y in zip(advantages,reference)) and any(x < -EPS and y < mean(reference)-EPS for x,y in zip(advantages,reference))
    example=[(-.05,.1925)]+[(x,x) for x in (.20,.18,.30,.25,.12,.08,.06)]
    fixed,sig,policy=masked_group(example)
    assert abs(fixed[0]-.17)<EPS
    for test in ([(-1,-1)]*8,[(0,.2)]*8,[(.1,.2)]*4+[(.15,.17)]*4):
        assert all(abs(x)<EPS for x in rewards_and_advantages(test)[1])
    out=dict(counts=counts,both=both,groups=len(groups),example=dict(bounds=example,rewards=fixed,advantages=sig,policy_advantages=policy),cases=differing_oracle_signs)
    print(json.dumps({k:v for k,v in out.items() if k!='cases'}))
    (HERE/'group_interval_reward.json').write_text(json.dumps(out,indent=1)+'\n')

if __name__=='__main__': main()
