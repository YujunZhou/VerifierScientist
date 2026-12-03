"""Count distinct business write sets versus raw state counts; reuse the full original replay."""
from collections import Counter
import json
import numpy as np
from guard_setup import HERE,read
from measure import READ
def main():
    elig=read(HERE/'cache_verification.json')['eligible']
    old={r['run']:r for r in read(HERE/'states.json')};new=read(HERE/'complete_states.json')
    output={}
    for arm in ['baseline','full_guard','public_route','public_single','public_group','public_replacement']:
        costs=[];raw=[];totals=Counter()
        for row in new:
            rid=row['run'];o=old[rid]
            z=(o['bundles'] if arm in o['bundles'] else row['bundles'])[arm]
            axes=set(map(tuple,z['pre_cols']))
            fixed={tuple(k.split('|')) for k,rank in o['graded'].items() if rank=='high'}-axes
            raw.append(1<<len(axes))
            if elig[row['task']]:
                uncertain_writes={k for k in axes if k[1] not in READ}
                fixed_writes={k for k in fixed if k[1] not in READ}
                count=(1<<len(uncertain_writes))-int(not fixed_writes)
                totals['eligible_bank_runs']+=count
            else:
                count=(1<<len(axes))-int(not fixed)
                totals['fallback_bank_runs']+=count
            costs.append(count)
        output[arm]=dict(raw=int(sum(raw)),raw_max=max(raw),bank_runs=sum(costs),bank_runs_max=max(costs),
                         bank_p95=float(np.quantile(costs,.95)),**totals)
    (HERE/'cache_cost.json').write_text(json.dumps(output,indent=1)+'\n')
if __name__=='__main__':main()
