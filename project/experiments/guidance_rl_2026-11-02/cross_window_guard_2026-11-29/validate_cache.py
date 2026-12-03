from collections import Counter,defaultdict
from pathlib import Path
import json,random
from guard_setup import HERE,EXP,read,table
from measure import Evaluator,ObservableAction,match_records,READ,WRITE_TABLE,bits,positive_indexes
from cached_replay import CachedReplay

def main():
    cohort={r['run']:r for r in read(EXP/'historical_shift_2026-11-29/rows.json')}
    old={r['run']:r for r in read(HERE/'states.json')};sims={};counts=Counter();eligible={}
    for row,data,_ in match_records(cohort):
        tid=row['task'];rid=row['run'];record=data['record']
        if tid not in sims:sims[tid]=Evaluator(Path(record['task_path'])),table(tid)
        sim,tab=sims[tid]; a=[ObservableAction.model_validate(x) for x in record['actions']]
        runner=CachedReplay(sim,a);eligible[tid]=bool(runner.conditional)
        r=old[rid];b=r['bundles']['full_guard'];axes=list(map(tuple,b['pre_cols']));active={tuple(k):i for i,k in enumerate(b['cols'])}
        keys=set(runner.counts);fixed={k for k in keys-set(axes) if tab[k]['estimated']=='high'}
        indices=range(1<<len(axes)) if runner.conditional else sorted({0,(1<<len(axes))-1,random.Random(rid).randrange(1<<len(axes))})
        for m in indices:
            picked={k for i,k in enumerate(axes) if m>>i&1}
            idx=sum(1<<active[k] for k in picked if k in active)
            assert runner.loss(fixed|picked)==b['states'][idx]
            counts['stored_full_state_comparisons']+=1
        # Four extra random assignments can include familiar predicted-ok cells, which are
        # not always present in the stored full-new-guard states.
        rng=random.Random(rid)
        for draw in range(4):
            removed={k for k in sorted(keys) if rng.random()<.5}
            gold=runner.full&~bits(positive_indexes(sim.run([x for x in a if x.surface!='tool_call' or (x.agent_role,x.tool_name) not in removed])))
            assert runner.loss(removed)==gold
            counts['new_native_comparisons']+=1
        counts['runs']+=1
    for ev,_ in sims.values():ev.base.close()
    (HERE/'cache_verification.json').write_text(json.dumps(dict(counts=counts,eligible=eligible),indent=1)+'\n')
if __name__=='__main__':main()
