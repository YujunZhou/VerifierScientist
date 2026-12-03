"""Use only public goals to find true substitute-role cases; evaluate using existing broad assignments."""
from pathlib import Path
import json
from guard_setup import HERE,EXP,read,table
from measure import COUT,match_records,ObservableAction,classify,WRITE_TABLE
from event_credit import statuses
from public_gate import public_groups

def main():
    rows={r['run']:r for r in read(EXP/'historical_shift_2026-11-29/rows.json')}
    previous={r['run']:r for r in read(HERE/'states.json')}
    new=read(HERE/('repair_states.json' if (HERE/'repair_states.json').exists() else 'repair_states_cached.json'))
    by={r['run']:r for r in new}
    loaded={}
    for row,snapshot,_ in match_records(rows):
        r=by[row['run']];t=r['task'];rid=r['run']
        if t not in loaded:loaded[t]=table(t),read(COUT/f'{t}.json')
        tab,g=loaded[t];acts=[ObservableAction.model_validate(a) for a in snapshot['record']['actions']]
        write=lambda a:a.tool_name in WRITE_TABLE and classify(a.tool_name,a.tool_args,a.tool_result) in ('success','unknown')
        chosen=public_groups(acts,tab,g['goals'],lambda xs:statuses(g,xs),write,require_replacement=True)
        fresh=chosen-set(map(tuple,previous[rid]['public_extra']))
        assert fresh<=set(map(tuple,r['extra_by_method']['public_group']))
        allow=set(map(tuple,previous[rid]['bundles']['public_route']['pre_cols']))|fresh
        b=r['bundles']['public_group'];axes=list(map(tuple,b['cols']))
        proj=[i for i,k in enumerate(axes) if k in allow]
        vals=[b['states'][sum(1<<j for i,j in enumerate(proj) if m>>i&1)] for m in range(1<<len(proj))]
        active=[j for j in range(len(proj)) if any(x!=vals[m^(1<<j)] for m,x in enumerate(vals) if not m>>j&1)]
        reduced=[vals[sum(1<<j for i,j in enumerate(active) if m>>i&1)] for m in range(1<<len(active))]
        r['bundles']['public_replacement']=dict(cols=[axes[proj[i]] for i in active],states=reduced,pre_cols=sorted(allow),
                                             replay_count=1<<len(allow),env_probe_extra=0,count_queries=0)
        r['extra_by_method']['public_replacement']=sorted(fresh)
    (HERE/'complete_states.json').write_text(json.dumps(new)+'\n')
if __name__=='__main__':main()
