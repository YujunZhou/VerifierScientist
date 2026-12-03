"""Fixed label-free grading rules for the previously archived query lists."""
from collections import Counter, defaultdict
from pathlib import Path
import json
from analyze import count
from stream import OUT, EXP, CREDIT, EVIDENCE, read, match_records, Evaluator, ObservableAction, positive_indexes, summarize_cells, digest


def main():
    cohort={r['run']:r for r in read(EXP/'historical_shift_2026-11-29/rows.json')}
    base={r['run']:r for r in read(CREDIT/'runs.json')}
    priors=defaultdict(Counter)
    for x in read(EVIDENCE/'development_memory.json'):
        priors[x['domain'],x['role'],x['tool']][x['label']]+=1
    plans={(p['task'],p['window']-1,p['fold']):p for p in read(OUT/'plans.json') if p['reviewer']=='ideal' and p['method']=='prior'}
    groups=defaultdict(list); sims={}; acts={}; sources={}
    for row, raw, _ in match_records(cohort):
        t=row['task'];rid=row['run']
        groups[t,row['window']].append(row)
        if t not in sims:sims[t]=Evaluator(Path(raw['record']['task_path']))
        acts[rid]=[ObservableAction.model_validate(a) for a in raw['record']['actions']]
        sources[rid]={a.sequence_num:(a.agent_role,a.tool_name) for a in acts[rid] if a.surface=='tool_call'}
    totals=defaultdict(Counter);cache={}
    for t in sorted(sims):
        sim=sims[t];dom=sim.task.domain
        for fold in range(2):
            memory=defaultdict(set)
            for w in range(4):
                if (t,w) not in groups:continue
                gr=sorted(groups[t,w],key=lambda r:digest(r['run']))
                cc=summarize_cells(gr[4*fold:4*fold+4])
                evaluation=gr[4*(1-fold):4*(1-fold)+4]
                picked=[tuple(k) for k in plans[t,w,fold]['picked']]
                ideal={tuple(k) for k in plans[t,w,fold]['approved']}
                for rule,threshold in [('two_thirds',2/3),('three_quarters',.75),('nine_tenths',.9),('unanimous',1)]:
                    for only_low in (True,False):
                        name=f'{rule}/'+('low_only' if only_low else 'all_nonhigh')
                        answers=set()
                        for k in picked:
                            h=priors[dom,*k];n=sum(h.values())
                            p=(1+h['high'])/(2+n) if rule!='unanimous' else h['high']/n if n else 0
                            if n>=2 and p>=threshold and (not only_low or cc[k][0]=='low'):answers.add(k)
                        memory[name].update(answers)
                        totals[w+1,name].update(candidates=len(picked), elevated=len(answers),correct_high=len(answers&ideal),actual_high=len(ideal))
                        for row in evaluation:
                            rid=row['run'];r=base[rid]
                            seq=frozenset(r['pred']['seq']) | {seq for seq,k in sources[rid].items() if k in memory[name]}
                            if (rid,seq) not in cache:
                                if seq==frozenset(r['pred']['seq']):
                                    cache[rid,seq]=r['pred']['lost']
                                else:
                                    kept=[a for a in acts[rid] if a.sequence_num not in seq]
                                    cache[rid,seq]=sorted(set(r['full'])-set(positive_indexes(sim.run(kept))))
                            totals[w+1,name].update(count(r,cache[rid,seq]))
    (OUT/'thresholds.json').write_text(json.dumps({f'{w}/{name}':dict(c) for (w,name),c in totals.items()},indent=1)+'\n')
    for sim in sims.values():sim.base.close()

if __name__=='__main__':main()
