"""Cross-fit a sequence of bounded audits. Only the design half supplies query candidates and labels."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import sys
import numpy as np

OUT=Path(__file__).resolve().parent
EXP=OUT.parent
CREDIT=EXP/'historical_credit_2026-11-29'
sys.path.insert(0,str(CREDIT))
from replay_credit import COUT, EVIDENCE, Evaluator, ObservableAction, read, match_records, positive_indexes, statuses
from review_credit import summarize_cells

METHODS=('frequency','low_frequency','novel','prior','public','mix','environment','joint_public','joint_environment')


def digest(t):
    return sha256(('stream-20261129/'+t).encode()).digest()


def main():
    cohort={r['run']:r for r in read(EXP/'historical_shift_2026-11-29/rows.json')}
    base={r['run']:r for r in read(CREDIT/'runs.json')}
    simulators, rubrics, actions, alternate, prior = {}, {}, {}, {}, defaultdict(Counter)
    groups=defaultdict(list)
    proposals=read(EVIDENCE/'development_memory.json')
    for x in proposals:
        prior[x['domain'],(x['role'],x['tool'])][x['label']]+=1
    for row,snapshot,_ in match_records(cohort):
        tid,rid=row['task'],row['run']
        if tid not in simulators:
            simulators[tid]=Evaluator(Path(snapshot['record']['task_path']))
            rubrics[tid]=read(COUT/f'{tid}.json')
            alternate[tid]={(role,tool):p for role,tool,p in read(EVIDENCE/'full_tables'/f'{tid}_base.json')['labels']}
        groups[tid,row['window']].append(row)
        actions[rid]=[ObservableAction.model_validate(a) for a in snapshot['record']['actions']]
    tasks={t for t,w in groups}
    assert not tasks.intersection(x['task'] for x in proposals)
    sources={r: {a.sequence_num:(a.agent_role,a.tool_name) for a in v if a.surface=='tool_call'} for r,v in actions.items()}
    effects_cache={}
    def effects(rid, keys):
        row=base[rid]
        predicted=frozenset(row['pred']['seq'])
        removed=predicted | {seq for seq,key in sources[rid].items() if key in keys}
        if (rid,removed) not in effects_cache:
            rest=[a for a in actions[rid] if a.sequence_num not in removed]
            if removed==predicted:
                lost=tuple(row['pred']['lost'])
                public=row['pred']['public_loss']
            else:
                after=positive_indexes(simulators[row['task']].run(rest))
                lost=tuple(sorted(set(row['full'])-set(after)))
                public=row['public_C']-float(statuses(rubrics[row['task']],rest).mean())
            effects_cache[rid,removed]=(lost,public)
        return effects_cache[rid,removed]
    def impact(design, keyset):
        env=public=0.
        for row in design:
            rid=row['run']
            lost, pub=effects(rid,keyset)
            frozen=base[rid]['pred']
            env+=sum(base[rid]['weights'][i] for i in set(lost)-set(frozen['lost']))
            public+=max(0,pub-frozen['public_loss'])
        return env,public
    outcomes=[]
    plans=[]
    for tid in sorted(tasks):
        domain=simulators[tid].task.domain
        for fold in range(2):
            seen=set()
            audits=defaultdict(dict)
            for w in range(4):
                group=groups.get((tid,w))
                if not group:
                    continue
                ordered=sorted(group,key=lambda r:digest(r['run']))
                design=ordered[4*fold:4*fold+4];evaluation=ordered[4*(1-fold):4*(1-fold)+4]
                assert len(design)==len(evaluation)==4
                assert not {r['run'] for r in design}.intersection(r['run'] for r in evaluation)
                cells=summarize_cells(design)
                candidates=[key for key,(grade,_) in cells.items() if grade!='high']
                freq={key:sum(cells[key][1].values()) for key in candidates}
                def risk(k):
                    h=prior[domain,k]
                    return (h['high']+1)/(sum(h.values())+2)
                scores={key:impact(design,{key}) for key in candidates}
                pairs={pair:impact(design,set(pair)) for pair in combinations(sorted(candidates),2) if pair[0][1]==pair[1][1]}
                for method in METHODS:
                    for reviewer in ['ideal','base_table']:
                        memory=audits[method,reviewer]
                        avail=[key for key in candidates if key not in memory and (method!='novel' or key not in seen)]
                        def priority(k):
                            if method=='frequency':return freq[k]
                            if method in ('low_frequency','novel'):return 0
                            if method=='prior':return risk(k)
                            if method in ('public','joint_public'):return scores[k][1]
                            if method=='mix':return scores[k][1]*risk(k)
                            return scores[k][0]
                        def rank(k):
                            return (-priority(k),cells[k][0]!='low',-freq[k],k)
                        picked=sorted(avail,key=rank)[:2]
                        if method in ('joint_environment','joint_public') and len(picked)==2:
                            component=int(method=='joint_public')
                            best=tuple(picked)
                            value=impact(design,set(best))[component]
                            for pair,metrics in pairs.items():
                                if set(pair)<=set(avail) and metrics[component]>value+1e-8:
                                    best,value=pair,metrics[component]
                            picked=list(best)
                        supported=[]
                        for key in picked:
                            if reviewer=='ideal':
                                labels=cells[key][1]
                                assert len(labels)==1
                                high=set(labels)=={'high'}
                            else:
                                high=alternate[tid][key]=='high'
                            memory[key]=high
                            if high:supported.append(key)
                        upgrade={k for k,value in memory.items() if value}
                        plans.append(dict(task=tid,window=w+1,fold=fold,method=method,reviewer=reviewer,picked=picked,
                                          new=[k for k in picked if k not in seen],approved=supported,memory=len(memory)))
                        for row in evaluation:
                            rid=row['run']
                            lost,_=effects(rid,upgrade)
                            outcomes.append(dict(task=tid,window=w+1,fold=fold,run=rid,method=method,reviewer=reviewer,lost=lost))
                # Past windows are fully observed after they finish. Never use their unbought labels.
                seen.update(k for record in group for k in sources[record['run']].values())
    (OUT/'plans.json').write_text(json.dumps(plans)+'\n')
    (OUT/'outcomes.json').write_text(json.dumps(outcomes)+'\n')
    for sim in simulators.values():
        sim.base.close()

if __name__=='__main__':
    main()
