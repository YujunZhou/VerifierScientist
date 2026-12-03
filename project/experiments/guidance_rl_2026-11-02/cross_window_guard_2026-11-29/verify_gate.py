"""Run the public-only routing function without access to current-task reference grades."""
from pathlib import Path
import json
from guard_setup import HERE,EXP,used,read,table
from measure import COUT,match_records,ObservableAction,classify,WRITE_TABLE
from event_credit import statuses
from public_gate import public_groups
def main():
    rows={r['run']:r for r in read(EXP/'historical_shift_2026-11-29/rows.json')}
    previous={r['run']:r for r in read(HERE/'states.json')}
    new={r['run']:r for r in read(HERE/('repair_states.json' if (HERE/'repair_states.json').exists() else 'repair_states_cached.json'))}
    loaded={};checked=0
    for r,snapshot,_ in match_records(rows):
        t=r['task'];rid=r['run']
        if t not in loaded:loaded[t]=table(t),read(COUT/f'{t}.json')
        tab,catalog=loaded[t];acts=[ObservableAction.model_validate(a) for a in snapshot['record']['actions']]
        write=lambda a:a.tool_name in WRITE_TABLE and classify(a.tool_name,a.tool_args,a.tool_result) in ('success','unknown')
        result=public_groups(acts,tab,catalog['goals'],lambda xs:statuses(catalog,xs),write)
        unseen=set(map(tuple,previous[rid]['public_extra']))
        assert result-unseen==set(map(tuple,new[rid]['extra_by_method']['public_group']))
        checked+=1
    assert checked==616
    (HERE/'public_gate_verified.json').write_text(json.dumps(dict(checked=checked))+'\n')
if __name__=='__main__':main()
