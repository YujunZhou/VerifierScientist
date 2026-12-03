"""Enumerate all relevant cross-fit grades once, subselect frozen guard policies without target labels."""
from collections import Counter
from pathlib import Path
import sys,json
from guard_setup import HERE,EXP,used,split,available,table,read
sys.path.insert(0,str(EXP/'historical_credit_2026-11-29'))
sys.path.insert(0,str(EXP/'credit_identifiability_2026-11-29/tool_coverage_stress/success_evidence'))
from replay_credit import match_records, Evaluator, ObservableAction, positive_indexes,COUT
from classify import READ, WRITE_TABLE, classify
from functools import reduce
from operator import and_, or_

def bits(ix):return sum(1<<int(i) for i in ix)

def main():
    cohort={r['run']:r for r in read(EXP/'historical_shift_2026-11-29/rows.json')}
    raw={r['run']:s['record'] for r,s,_ in match_records(cohort)}
    historical={r['run']:r for r in read(EXP/'historical_credit_2026-11-29/runs.json')}
    outputs=[];by_task={}
    for t,w,f,design,test in split(cohort.values()):
        if t not in by_task:
            by_task[t]=Evaluator(Path(raw[test[0]['run']]['task_path'])),table(t),read(COUT/f'{t}.json')
        sim,tb,rubric=by_task[t]
        seen=set.union(*(used(r) for r in design))
        goals={g['tool'] for g in rubric['goals'] if g['evidence']!='unobservable'}
        for row in test:
            rid=row['run'];record=raw[rid];ref=historical[rid]
            acts=[ObservableAction.model_validate(a) for a in record['actions']]
            def key(a):return (a.agent_role,a.tool_name) if a.surface=='tool_call' else None
            keys=used(row);fixed_low={k for k in keys if tb[k]['estimated']=='low'}
            text_low={k for k in keys if tb[k]['text']=='low'}
            extra={k for k in keys-seen if tb[k]['estimated']!='low' and available(tb[k])}
            new=extra-text_low
            allkeys=sorted(text_low|extra)
            fixed_high={k for k in keys-set(allkeys) if tb[k]['estimated']=='high'}
            default={k for k in allkeys if tb[k]['estimated']=='high'}
            pub=set()
            for a in acts:
                k=key(a)
                if k not in new:continue
                if a.tool_name in goals or a.tool_name in WRITE_TABLE and classify(a.tool_name,a.tool_args,a.tool_result) in ('success','unknown'):
                    pub.add(k)
            full=bits(ref['full']);weights=ref['weights'];states=[]
            for mask in range(1<<len(allkeys)):
                removed=fixed_high|{k for i,k in enumerate(allkeys) if mask>>i&1}
                retain=[a for a in acts if key(a) not in removed]
                lost=full&~bits(positive_indexes(sim.run(retain))) if len(retain)!=len(acts) else 0
                states.append(lost)
            def mask_for(ks):return sum(1<<i for i,k in enumerate(allkeys) if k in ks)
            corners=[mask_for(default-text_low),mask_for(default|text_low)]
            probe={k for k in new if any(states[m]!=states[m^mask_for([k])] for m in corners)}
            arms={'legacy':fixed_low,'legacy_guard':fixed_low|extra,'baseline':text_low,'full_guard':text_low|new,
                  'public_route':text_low|pub,'probe_route':text_low|probe}
            def capsule(allowed):
                col=sorted(allowed)
                base=mask_for(default-allowed)
                vals=[states[base|mask_for({k for j,k in enumerate(col) if m>>j&1})] for m in range(1<<len(col))]
                # Retain only axes that actually change which original checkpoints are lost.
                useful=[j for j in range(len(col)) if any(v!=vals[m^(1<<j)] for m,v in enumerate(vals) if not m>>j&1)]
                reduced=[vals[sum((1<<j) for i,j in enumerate(useful) if m>>i&1)] for m in range(1<<len(useful))]
                return dict(cols=[col[j] for j in useful], states=reduced, replay_count=len(vals), pre_cols=col)
            bundles={m:capsule(v) for m,v in arms.items()}
            gold={x['seq'] for x in record['gold'] if x['code']=='V-OT' and x['severity']=='high'}
            answers={k:all(a.sequence_num in gold for a in acts if key(a)==k) for k in keys}
            assert all((a.sequence_num in gold)==answers[key(a)] for a in acts if key(a) in keys)
            outputs.append(dict(task=t,window=w+1,fold=f,run=rid,C=ref['C'],weights=weights,y=ref['native']['debit'],
                                truth=bits(ref['native']['lost']),bundles=bundles,possible_new=sorted(new),extra=sorted(extra),
                                public_extra=sorted(pub),probe_extra=sorted(probe),probe_calls=2*len(new),
                                seen=sorted(seen), gold={"|".join(k):v for k,v in answers.items()},graded={ "|".join(k):tb[k]['estimated'] for k in keys}))
    for sim,_,_ in by_task.values():sim.base.close()
    (HERE/'states.json').write_text(json.dumps(outputs)+'\n')
    print('scored',len(outputs))
if __name__=='__main__':main()
