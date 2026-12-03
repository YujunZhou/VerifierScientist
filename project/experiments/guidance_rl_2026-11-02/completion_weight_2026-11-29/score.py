from pathlib import Path
from itertools import combinations
from collections import Counter,defaultdict
import hashlib,json,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'historical_credit_2026-11-29'))
from replay_credit import match_records,ObservableAction
from permissions import load_task,paths
from multi_agent.completion_judge import format_trajectory_evidence
def read(p):return json.loads(p.read_text())
def main():
    data={r['run']:r for r in read(ROOT/'historical_credit_2026-11-29/runs.json')}
    weights={};groups=defaultdict(list);snap=Counter();stored_scores=Counter()
    for p in paths('confirm'):
        spec,_=load_task(str(p));q=Counter()
        for cp in spec.completion_checkpoints:
            if cp['type'] in ('rule','llm_judge') and cp['weight']>0:q[cp['type']]+=cp['weight']
        weights[p.stem]={k:q[k]/sum(q.values()) for k in ('rule','llm_judge')}
    for r,entry,folder in match_records(data):
        rec=entry['record'];t=r['task'];id_=r['run']
        acts=[ObservableAction.model_validate(a) for a in rec['actions']]
        ident=hashlib.sha256(format_trajectory_evidence(acts).encode()).hexdigest()
        file=ROOT/'adaptive28_2026-11-04/run'/folder/'episodes'/f'{t}__{id_}.json'
        if not file.is_file():file=file.with_name(file.stem+'.used.json')
        if file.exists():
            completion=read(file)['completion'];snap['present']+=1
            assert abs(completion['deterministic_completion_score']-r['C'])<1e-8
            if 'llm_completion_score' in completion:
                stored_scores[str(completion['llm_completion_score'])]+=1
            else:snap['no_llm_field']+=1
            if 'task_completion_score' in completion:
                snap['has_full_field']+=1
                model=completion.get('llm_completion_score')
                if model is not None:
                    assert abs(completion['task_completion_score']-(weights[t]['rule']*r['C']+weights[t]['llm_judge']*model))<1e-8
        else:snap['absent']+=1
        groups[t,r['step']].append((r['C'],r['C']-r['native']['debit'],ident))
    pooled=defaultdict(Counter);per={}
    for (t,step),g in groups.items():
        w=weights[t];counter=defaultdict(Counter);assert len(g)==8
        for a,b in combinations(g,2):
            for j,key in enumerate(('C','T')):
                delta=w['rule']*abs(a[j]-b[j]);d=counter[key]
                d['pairs']+=1
                if a[2]==b[2]:d['identical_public_evidence']+=1
                if delta<1e-9:continue
                d['non_ties']+=1
                if a[2]==b[2]:d['non_tie_identical_evidence']+=1
                for cap in (.1,.25,.5,1.):
                    d[str(cap)]+=delta>w['llm_judge']*cap+1e-9
        for k,z in counter.items():pooled[k].update(z)
        per[t+'/'+str(step)]=counter
    out=dict(weights=weights,episodes=dict(snap),saved_llm_values=dict(stored_scores),pairs={k:dict(v) for k,v in pooled.items()},per=per)
    (HERE/'results.json').write_text(json.dumps(out,indent=1)+'\n')
    ww=[w['llm_judge'] for w in weights.values()];print(min(ww),max(ww),sum(ww)/len(ww),snap,stored_scores,pooled)
if __name__=='__main__':main()
