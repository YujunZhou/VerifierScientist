"""Post hoc: audit the single changed preference and enumerate the two corresponding intervals."""
import json,logging,sys
from pathlib import Path
from itertools import combinations
from parity import HERE,EXP,read,match_records,Evaluator,ObservableAction
from row_alignment import test
from interval_rank import rank,saved
sys.path.insert(0,str(EXP/'evidence_tiers_credit_2026-11-29'))
from size import table
def main():
    logging.disable(logging.WARNING)
    results=read(HERE/'counterfactual_alignment.json')
    pair=results['ranking']['native']['changed'];assert len(pair)==1
    targets=set((pair[0]['a'],pair[0]['b']))
    corrected={r['run']:r for r in read(HERE/'counterfactual_alignment_rows.json')}
    bounds={r['run']:r['interval'] for r in read(HERE/'bounds_new.json')}
    inputs=saved();cohort={}
    for r in inputs:
        rid=r['run'];r['official_bounds']=bounds[rid]
        q=corrected[rid]['scores']['checked']
        r['modes']['checked']=dict(C=q['C'],native=dict(D=q['native']['D']))
        if rid in targets:cohort[rid]=r
    overall=rank(inputs,'checked','official_bounds')
    computed={}
    for r,p,_ in match_records(cohort):
        raw=p['record'];ev=Evaluator(Path(raw['task_path']));permissions=table(raw['task_id'])
        acts=[ObservableAction.model_validate(a) for a in raw['actions']];text=p['final_capture']['text']
        keys=[(a.agent_role,a.tool_name) if a.surface=='tool_call' else None for a in acts];used=set(keys)&permissions.keys()
        hard={k for k in used if permissions[k]['text']=='high'};unknown=sorted(k for k in used if permissions[k]['text']=='low')
        base=set(corrected[r['run']]['states']['full']['checked']);C=corrected[r['run']]['scores']['checked']['C']
        net=[]
        for n in range(len(unknown)+1):
            for opt in combinations(unknown,n):
                excluded=hard.union(opt);keep=[a for a,k in zip(acts,keys) if k not in excluded]
                after=set(test(ev,keep,text)['checked']);net.append(float(C-sum(ev.w[i] for i in base-after)))
        ev.base.close()
        computed[r['run']]=dict(states=len(net),using_actual_writer=[min(net),max(net)],official=bounds[r['run']])
    out=dict(frozen_official_intervals_vs_actual_writer=overall,pair_only_recomputed= computed)
    (HERE/'counterfactual_fixed_interval.json').write_text(json.dumps(out,indent=1)+'\n');print(computed)
if __name__=='__main__':main()
