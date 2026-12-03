from collections import Counter
import json
from guard_setup import HERE,EXP,read,table

def main():
    old={r['run']:r for r in read(HERE/'states.json')}
    repaired={r['run']:r for r in read(HERE/'complete_states.json')}
    cohort=read(EXP/'historical_shift_2026-11-29/rows.json');total={}
    tables={t:table(t) for t in {r['task'] for r in cohort}}
    for row in cohort:
        rid=row['run'];tb=tables[row['task']]
        groups={**old[rid]['bundles'],**repaired[rid]['bundles']}
        for name,bundle in groups.items():
            cols=set(map(tuple,bundle['pre_cols']))
            z=total.setdefault(name,Counter());seen_high=set();pending_high=set();neutral=set();pending_neutral=set()
            for role,tool,p,y,n in row['cells']:
                k=(role,tool)
                if tb[k]['text']!='ok':continue
                if y=='high':
                    seen_high.add(k)
                    z['high_calls']+=n
                    if k in cols:
                        z['high_calls_in_bounds']+=n;pending_high.add(k)
                else:
                    neutral.add(k);z['nonhigh_calls']+=n
                    if k in cols:
                        z['nonhigh_calls_in_bounds']+=n;pending_neutral.add(k)
            z.update(positive_runs=bool(seen_high),any_included_runs=bool(pending_high),all_included_runs=bool(seen_high and pending_high==seen_high),
                     positive_run_cells=len(seen_high),included_positive_run_cells=len(pending_high),
                     nonhigh_run_cells=len(neutral),included_nonhigh_run_cells=len(pending_neutral))
    (HERE/'permission_coverage.json').write_text(json.dumps(total,indent=1)+'\n')
if __name__=='__main__':main()
