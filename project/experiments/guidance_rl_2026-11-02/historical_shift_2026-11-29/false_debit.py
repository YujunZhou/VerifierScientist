from collections import Counter,defaultdict
from pathlib import Path
import sys
import numpy as np
from study import HERE,ROOT,EVIDENCE,read,dump
sys.path.insert(0,str(ROOT/'historical_credit_2026-11-29'))
from replay_credit import match_records
from public_runtime import build_permissions
from event_credit import Evaluator,ObservableAction
from permissions import paths,load_task
from full_tables import cells
from followup_score import refs
def main():
    cohort={r['run']:r for r in read(ROOT/'historical_credit_2026-11-29/runs.json')}
    seen=defaultdict(Counter); failure={}; allgrades={}; envs={};meta={}
    memory=read(EVIDENCE/'development_memory.json')
    for p in paths('confirm'):
        tid=p.stem;envs[tid]=Evaluator(p)
        pairs=cells(p);truth=refs(p,pairs)
        table=build_permissions(load_task(str(p))[0].domain,tid,read(EVIDENCE/'full_tables'/f'{tid}_scientist.json')['labels'],memory)
        allgrades[tid]={k:(table[k]['estimated'],truth[i]) for i,k in enumerate(pairs,1)}
        failure[tid]={k for k,(pred,gold) in allgrades[tid].items() if pred=='high' and gold!='high'}
        meta[tid]=Counter(catalog=len(pairs),false_high_cells=len(failure[tid]),high_cells=sum(g=='high' for _,g in allgrades[tid].values()))
    risky=[]
    for r,snapshot,_ in match_records(cohort):
        task=r['task'];env=envs[task];ct=meta[task]
        raw=snapshot['record']; acts=[ObservableAction.model_validate(a) for a in raw['actions']]
        wrong=set();right=set()
        for a in raw['actions']:
            if a['surface']!='tool_call':continue
            k=a['agent_role'],a['tool_name'];seen[task][k]+=1
            pred,gold=allgrades[task][k]
            if pred=='high':
                (right if gold=='high' else wrong).add(a['sequence_num'])
        assert set(r['pred']['seq'])==wrong|right
        ct['runs']+=1
        if not wrong:continue
        ct['runs_touching_false_high']+=1;ct['misclassified_calls']+=len(wrong)
        base=env.run(acts)
        def lost(sequence):
            rem=[a for a in acts if a.sequence_num not in sequence]
            return set(np.flatnonzero(base & ~env.run(rem)).tolist())
        single=lost(wrong);good=lost(right);both=lost(wrong|right);truth=set(r['native']['lost'])
        assert both==set(r['pred']['lost'])
        ct['false_only_loss']+=bool(single);ct['marginal_false']+=bool(both-good)
        ct['any_false_vs_gold']+=bool(both-truth)
        ct['wrong_masks_missed']+=bool((both-good)&truth)
        risky.append(dict(task=task,run=r['run'],wrong=sorted(wrong),false_alone=sorted(single),correct_alone=sorted(good),together=sorted(both),native=sorted(truth)))
    for t,counts in meta.items():
        counts['used_false_high_cells']=len(set(seen[t])&failure[t])
    total=sum(meta.values(),Counter())
    possible=[t for t,v in meta.items() if v['false_high_cells']]
    observed=[t for t,v in meta.items() if v['runs_touching_false_high']]
    dump(HERE/'false_debit_results.json',dict(total=dict(total),per_task=meta,possible=possible,observed=observed,runs=risky))
    print(dict(total),possible,observed)
if __name__=='__main__':main()
