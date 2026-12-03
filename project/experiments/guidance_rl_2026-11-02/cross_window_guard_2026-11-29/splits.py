"""Exhaust all sibling reference designs for both previously known numerical underbounds."""
from collections import defaultdict,Counter
from itertools import combinations
from pathlib import Path
import json
from guard_setup import HERE,EXP,used,available,table,read
from public_gate import public_groups
from measure import Evaluator,ObservableAction,match_records,COUT,WRITE_TABLE,classify,positive_indexes,bits
from event_credit import statuses

def main():
    rows=read(EXP/'historical_shift_2026-11-29/rows.json')
    old=read(EXP/'evidence_tiers_credit_2026-11-29/outside_cases.json')
    targets={r['run'] for r in old if r['truth']>r['intervals']['all_text_low'][1]+1e-8}
    assert len(targets)==2
    cohort={r['run']:r for r in rows if r['run'] in targets}
    out=[]
    for target,snapshot,_ in match_records(cohort):
        raw=snapshot['record'];t=raw['task_id'];ref=next(r for r in old if r['run']==target['run'])
        y=ref['truth'];tab=table(t)
        ev=Evaluator(Path(raw['task_path']));rubric=read(COUT/f'{t}.json')
        goals={g['tool'] for g in rubric['goals'] if g['evidence']!='unobservable'}
        acts=[ObservableAction.model_validate(a) for a in raw['actions']]
        def key(a):return (a.agent_role,a.tool_name) if a.surface=='tool_call' else None
        keys=used(target);siblings=[r for r in rows if r['task']==t and r['window']==target['window'] and r['run']!=target['run']]
        orig={k for k in keys if tab[k]['text']=='low'}
        high={k for k in keys if tab[k]['text']=='high'}
        native={v['seq'] for v in raw['gold'] if v['code']=='V-OT' and v.get('severity')=='high'}
        gold={key(a) for a in acts if a.sequence_num in native}
        blank=bits(positive_indexes(ev.run(acts))); cache={}
        def val(delkeys):
            rem=frozenset(k for k in delkeys if k in keys)
            if rem not in cache:
                lost=blank&~bits(positive_indexes(ev.run([a for a in acts if key(a) not in rem])))
                cache[rem]=(sum(v for i,v in enumerate(ev.w) if lost>>i&1),lost)
            return cache[rem]
        false_ok={k for k in gold if tab[k]['text']=='ok'}
        def answers(uncertain):
            us=sorted(uncertain)
            fixed=high-uncertain
            states=[val(fixed|set(k for j,k in enumerate(us) if m>>j&1)) for m in range(1<<len(us))]
            vals=[s[0] for s in states]
            return bool(min(vals)-1e-8<=y<=max(vals)+1e-8),any(s[1]==val(gold)[1] for s in states)
        def best(u):return answers(u)[0]
        counts=Counter();diagnose=[]
        for size in range(1,len(false_ok)+1):
            for ks in combinations(sorted(false_ok),size):
                if best(orig|set(ks)):
                    diagnose.append(ks)
            if diagnose:break
        details={str(k):dict(occurs=sum(k in used(s) for s in siblings),prior=tab[k]['calibration'],goal=k[1] in goals) for labels in diagnose for k in labels}
        write=lambda a:a.tool_name in WRITE_TABLE and classify(a.tool_name,a.tool_args,a.tool_result) in ('success','unknown')
        public_full=public_groups(acts,tab,rubric['goals'],lambda xs:statuses(rubric,xs),write)
        public_replacement=public_groups(acts,tab,rubric['goals'],lambda xs:statuses(rubric,xs),write,require_replacement=True)
        for design in combinations(siblings,4):
            seen=set.union(*(used(s) for s in design))
            extra={k for k in keys-seen-orig if tab[k]['estimated']!='low' and available(tab[k])}
            pub={key(a) for a in acts if key(a) in extra and (a.tool_name in goals or a.tool_name in WRITE_TABLE and classify(a.tool_name,a.tool_args,a.tool_result) in ('success','unknown'))}
            probe={k for k in extra if any(val(corner)[1]!=val(corner^{k})[1] for corner in [high,high|orig])}
            counts.update(n=1,full=best(orig|extra),public=best(orig|pub),probe=best(orig|probe),
                          full_exact_items=answers(orig|extra)[1], all_causal_keys_reachable=any(set(combo)<=extra for combo in diagnose),
                          public_joint_exact=answers(orig|pub|public_full)[1],replacement_exact=answers(orig|pub|public_replacement)[1])
        out.append(dict(task=t,window=target['window']+1,run=target['run'],counts=counts,minimal_missing_ok_sets=diagnose,keys=details))
        ev.base.close()
    (HERE/'split_sensitivity.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':main()
