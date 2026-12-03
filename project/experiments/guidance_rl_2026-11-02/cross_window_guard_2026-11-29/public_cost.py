"""Measure exact numbers of identity hypotheses for text-and-receipt screening without any private completion replay."""
from collections import Counter,defaultdict
from guard_setup import HERE,EXP,read,table
from measure import COUT,match_records,ObservableAction,classify,WRITE_TABLE
from event_credit import statuses
from public_gate import public_groups
import json
def main():
    rows={r['run']:r for r in read(EXP/'historical_shift_2026-11-29/rows.json')}
    old={r['run']:r for r in read(HERE/'states.json')};totals={False:Counter(),True:Counter()};largest={False:0,True:0};loaded={};bytask=defaultdict(Counter)
    for row,snapshot,_ in match_records(rows):
        t=row['task'];rid=row['run']
        if t not in loaded:loaded[t]=table(t),read(COUT/f'{t}.json')
        tab,g=loaded[t];acts=[ObservableAction.model_validate(a) for a in snapshot['record']['actions']]
        write=lambda a:a.tool_name in WRITE_TABLE and classify(a.tool_name,a.tool_args,a.tool_result) in ('success','unknown')
        baseline=set(map(tuple,old[rid]['bundles']['public_route']['pre_cols']))
        for mode in [False,True]:
            calls=Counter()
            def visible(actions):
                calls['status_calls']+=1
                return statuses(g,actions)
            opened=public_groups(acts,tab,g['goals'],visible,write,require_replacement=mode)
            n=len(baseline|opened)
            totals[mode].update(calls);totals[mode].update(states=1<<n,affected=bool(opened-baseline))
            largest[mode]=max(largest[mode],1<<n)
            bytask[t]['replacement' if mode else 'full']+=1<<n
    (HERE/'public_cost.json').write_text(json.dumps({t:dict(**a,max_states=largest[t]) for t,a in totals.items()},indent=1)+'\n')
    (HERE/'cost_by_task.json').write_text(json.dumps(bytask,indent=1)+'\n')
if __name__=='__main__':main()
