"""Decompose current review vs carried answers, grading effect, and role-permuted priors."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import json
import numpy as np
from analyze import count
from stream import OUT, EXP, CREDIT, EVIDENCE, read, match_records, Evaluator, ObservableAction, positive_indexes, summarize_cells, digest

def main():
    cohort={r['run']:r for r in read(EXP/'historical_shift_2026-11-29/rows.json')}
    base={r['run']:r for r in read(CREDIT/'runs.json')}
    mem=read(EVIDENCE/'development_memory.json')
    priors=defaultdict(Counter)
    for x in mem:
        priors[x['domain'],x['role'],x['tool']][x['label']]+=1
    groups=defaultdict(list); sims={};acts={}; cells_by_run={}
    for r,snapshot,_ in match_records(cohort):
        t=r['task'];rid=r['run']
        if t not in sims:
            sims[t]=Evaluator(Path(snapshot['record']['task_path']))
        acts[rid]=[ObservableAction.model_validate(a) for a in snapshot['record']['actions']]
        cells_by_run[rid]={a.sequence_num:(a.agent_role,a.tool_name) for a in acts[rid] if a.surface=='tool_call'}
        groups[t,r['window']].append(r)
    totals=defaultdict(Counter); queries=defaultdict(Counter); per=defaultdict(Counter); records=[]
    plans={(p['task'],p['window']-1,p['fold']):p for p in read(OUT/'plans.json') if p['method']=='prior' and p['reviewer']=='ideal'}
    cache={}
    def lost(r, upgraded):
        rid=r['run']
        remove=frozenset(r['pred']['seq'])|{seq for seq,key in cells_by_run[rid].items() if key in upgraded}
        if (rid,remove) not in cache:
            if remove==frozenset(r['pred']['seq']):
                cache[rid,remove]=r['pred']['lost']
            else:
                rest=[a for a in acts[rid] if a.sequence_num not in remove]
                cache[rid,remove]=sorted(set(r['full'])-set(positive_indexes(sims[r['task']].run(rest))))
        return cache[rid,remove]
    for t in sorted(sims):
        sim=sims[t]; d=sim.task.domain
        available={(role,tool) for k,(dom,role,tool) in enumerate(priors) if dom==d}
        by_tool=defaultdict(list)
        for role,tool in sorted(available):
            by_tool[tool].append(role)
        permutations={}
        for seed in range(20):
            rng=np.random.default_rng(seed)
            permutations[seed]={(r,tool):alt for tool,roles in sorted(by_tool.items()) for r,alt in zip(roles,rng.permutation(roles))}
        alternate={(r,tool):grade for r,tool,grade in read(EVIDENCE/'full_tables'/f'{t}_base.json')['labels']}
        for fold in range(2):
            verified=set();asked=set(); histories=defaultdict(dict)
            for w in range(4):
                if (t,w) not in groups:continue
                gr=sorted(groups[t,w], key=lambda r:digest(r['run']))
                design=gr[4*fold:4*fold+4];evaluation=gr[4*(1-fold):4*(1-fold)+4]
                cc=summarize_cells(design); candidates={k for k,(p,v) in cc.items() if p!='high'}
                prior_plan=plans[t,w,fold]
                selection={tuple(k) for k in prior_plan['picked']}; yes={tuple(k) for k in prior_plan['approved']}
                assert (not selection.intersection(asked)) and yes<=selection
                checked=Counter(asked=len(selection),true_high=len(yes),base_high=sum(alternate[k]=='high' for k in selection),
                                base_correct_high=sum(alternate[k]=='high' for k in yes))
                queries[w+1].update(checked)
                source={'past':verified,'current':yes,'combined':verified|yes,'guess_high':asked|selection}
                for seed,mapping in permutations.items():
                    old=histories[seed]
                    def ranking(k):
                        role,tool=k
                        h=priors[d,mapping.get(k,role),tool]
                        return (-(1+h['high'])/(2+sum(h.values())),cc[k][0]!='low',-sum(cc[k][1].values()),k)
                    pick=sorted(candidates-set(old),key=ranking)[:2]
                    for key in pick:
                        assert len(cc[key][1])==1
                        old[key]=set(cc[key][1])=={'high'}
                    source[f'shuffle_{seed}']={k for k,x in old.items() if x}
                for row in evaluation:
                    rid=row['run']
                    r=base[rid]
                    for label,ch in source.items():
                        result=lost(r,ch);stat=count(r,result)
                        totals[w+1,label].update(stat)
                        per[t,w+1,label].update(stat)
                        if label in ('past','current','combined','guess_high') and w==3 and set(result)!=set(r['pred']['lost']):
                            records.append(dict(task=t,run=rid,source=label,lost=result,prior=r['pred']['lost'],native=r['native']['lost']))
                verified.update(yes);asked.update(selection)
    final={f'{w}/{label}':dict(c) for (w,label),c in totals.items()}
    (OUT/'mechanism.json').write_text(json.dumps(dict(results=final,queries=queries,examples=records),indent=1)+'\n')
    for sim in sims.values():sim.base.close()

if __name__=='__main__':main()
