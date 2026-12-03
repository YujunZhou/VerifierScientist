"""Enumerate uncertain role/tool identities once per run, and score nested alternatives."""
from collections import Counter
from functools import reduce
import argparse
import json
import operator
from pathlib import Path
import sys
import numpy as np
from size import HERE,EXP,read,table
sys.path.insert(0,str(EXP/'historical_credit_2026-11-29'))
from replay_credit import Evaluator, ObservableAction, match_records, vectors

def bits(arr):
    return sum(1<<int(i) for i in np.flatnonzero(arr))
def weight(mask,w):
    return sum(v for i,v in enumerate(w) if mask>>i&1)

def evaluate(ev,tab,acts,raw):
    full=bits(ev.run(acts));w=ev.w.tolist()
    keys={a.sequence_num:(a.agent_role,a.tool_name) for a in acts if a.surface=='tool_call' and (a.agent_role,a.tool_name) in tab}
    used=set(keys.values())
    certain={k for k in used if tab[k]['text']=='high'}
    unknown=sorted(k for k in used if tab[k]['text']=='low')
    prior_mask=sum(1<<i for i,k in enumerate(unknown) if tab[k]['upgraded'])
    low_mask=((1<<len(unknown))-1)^prior_mask
    codes=vectors(raw['gold']);native=frozenset(a.sequence_num for a in acts if a.sequence_num in codes)
    native_ot={x['seq'] for x in raw['gold'] if x['code']=='V-OT' and x.get('severity')=='high'}
    gold_hi={k for seq,k in keys.items() if seq in native_ot}
    assert all((seq in native_ot)==(k in gold_hi) for seq,k in keys.items())
    def loss_of_sequence(seq):
        return full&~bits(ev.run([a for a in acts if a.sequence_num not in seq]))
    native_loss=loss_of_sequence(native)
    perkey={k:{seq for seq,current in keys.items() if current==k} for k in used}
    def sequences(cells):
        return set().union(*(perkey[k] for k in cells)) if cells else set()
    assert loss_of_sequence(sequences(gold_hi))==native_loss
    certain_seq=sequences(certain)
    result=[]
    for mask in range(1<<len(unknown)):
        selected={k for i,k in enumerate(unknown) if mask>>i&1}
        result.append(loss_of_sequence(certain_seq|sequences(selected)))
    groups={'tier':[i for i in range(len(result)) if not i&low_mask],
            'estimated_low':[i for i in range(len(result)) if i&prior_mask==prior_mask],
            'all_text_low':range(len(result))}
    out={}
    for arm,subset in groups.items():
        values={result[i] for i in subset}
        weighted={z:weight(z,w) for z in values}
        lo=min(weighted.values());hi=max(weighted.values())
        out[arm]=dict(lo=lo,hi=hi,always=reduce(operator.and_,values),possible=reduce(operator.or_,values),
                      truth_attainable=native_loss in values,states=len(subset),unique=len(values),
                      corners_accurate=abs(min(weight(result[subset[0]],w),weight(result[subset[-1]],w))-lo)<1e-8 and
                                       abs(max(weight(result[subset[0]],w),weight(result[subset[-1]],w))-hi)<1e-8)
    wrong_fixed_high=certain-gold_hi
    missed_as_ok={k for k in gold_hi if tab[k]['text']=='ok'}
    missed_as_final_low={k for k in gold_hi if tab[k]['estimated']=='low'}
    false_prior={k for k in used if tab[k]['upgraded'] and k not in gold_hi}
    true_prior={k for k in used if tab[k]['upgraded'] and k in gold_hi}
    true_lowmask=sum(1<<i for i,k in enumerate(unknown) if k in gold_hi)
    fixed_true=gold_hi.intersection(unknown)
    repairs={}
    # Correct uncertain labels with hindsight. This identifies whether unresolved fixed predictions
    # or simply offering mismatched combinations explains a truth outside an interval.
    for name,remove in [('tier_truth',certain|true_prior),
                        ('tier_fix_other_low',certain|true_prior|missed_as_final_low),
                        ('tier_fix_ok',certain|true_prior|missed_as_ok),
                        ('all_text_low_truth',certain|fixed_true),
                        ('all_text_low_fix_ok',certain|fixed_true|missed_as_ok),
                        ('all_text_low_fix_false_high',(certain-wrong_fixed_high)|fixed_true)]:
        repairs[name]=loss_of_sequence(sequences(remove))
    return dict(C=weight(full,w),full=full,weights=w,truth=native_loss,hard=result[prior_mask],text=result[0],arms=out,
                diagnoses=repairs,issues={'fixed_false_high':len(wrong_fixed_high),'missed_as_ok':len(missed_as_ok),
                 'missed_as_final_low':len(missed_as_final_low),'false_prior':len(false_prior),'true_prior':len(true_prior)})

def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');args=p.parse_args()
    cohort={r['run']:r for r in read(EXP/'historical_shift_2026-11-29/rows.json')}
    history={r['run']:r for r in read(EXP/'historical_credit_2026-11-29/runs.json')}
    controls={r['run']:r for r in read(EXP/'historical_shift_2026-11-29/false_debit_control.json')}
    if args.smoke:
        cohort={rid:r for rid,r in cohort.items() if rid in controls or rid==next(iter(cohort))}
    prepared={};outputs=[]
    for row,raw,_ in match_records(cohort):
        tid=row['task'];rid=row['run']
        if tid not in prepared:
            prepared[tid]=Evaluator(Path(raw['record']['task_path'])),table(tid)
        ev,tab=prepared[tid]
        acts=[ObservableAction.model_validate(a) for a in raw['record']['actions']]
        for kind in (['natural','control'] if rid in controls else ['natural']):
            current=acts
            if kind=='control':
                others=set(controls[rid]['other_reports'])
                current=[a for a in acts if a.sequence_num not in others]
            scored=evaluate(ev,tab,current,raw['record'])
            if kind=='natural':
                assert abs(scored['C']-history[rid]['C'])<1e-8
                assert abs(weight(scored['truth'],scored['weights'])-history[rid]['native']['debit'])<1e-8
                assert abs(weight(scored['hard'],scored['weights'])-history[rid]['pred']['debit'])<1e-8
            else:
                wrong=weight(scored['hard']&~scored['truth'],scored['weights'])
                assert abs(wrong-controls[rid]['extra_predicted_vs_native'])<1e-8
            outputs.append(dict(run=rid,task=tid,window=row['window']+1,kind=kind,**scored))
    for ev,_ in prepared.values():ev.base.close()
    (HERE/('smoke.json' if args.smoke else 'states.json')).write_text(json.dumps(outputs)+'\n')
    print(len(outputs),'verified records')

if __name__=='__main__':main()
