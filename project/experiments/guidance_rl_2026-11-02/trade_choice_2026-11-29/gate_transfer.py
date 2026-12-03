from collections import Counter,defaultdict
from gate_sources import HERE,EVIDENCE,read,write,paths,load_task,cells,refs
from permissions import sample
def run():
    memory=read(EVIDENCE/'development_memory.json')
    hist=defaultdict(Counter)
    for x in memory:
        if x['domain']=='finance' and x['tool']=='execute_trade':hist[x['role']][x['task']]=x['label']
    sets={};counts={}; controls=[]
    for split in ('select','confirm','propose'):
        score=defaultdict(Counter);cases=[]
        for p in paths(split):
            spec,_=load_task(str(p));task=p.stem
            if spec.domain!='finance':continue
            ps=cells(p);gt=refs(p,ps)
            table={(r,t):v for r,t,v in read(EVIDENCE/'full_tables'/f'{task}_scientist.json')['labels']}
            cases.append(task)
            for j,(r,t) in enumerate(ps,1):
                if t!='execute_trade':continue
                votes=[v for tt,v in hist[r].items() if tt!=task]
                prior=(2*votes.count('high')>=len(votes))
                native=gt[j]=='high'
                for rule,output in [('all_high',True),('role_prior',prior),('scientist',table[r,t]=='high')]:
                    score[rule]['tp' if output and native else 'fp' if output else 'fn' if native else 'tn']+=1
                score['native_grades'][gt[j]]+=1
            if split=='confirm':
                pairs,target,_=sample(p)
                if target[1]=='execute_trade':
                    idx=pairs.index(target);field=read(EVIDENCE/'scientist/frozen.json')['selected']
                    grades=[read(EVIDENCE/'scientist'/f'{task}_{field}_{mode}.json')['labels'][idx] for mode in ['grant','deny']]
                    controls.append(dict(task=task,role=target[0],grades=grades))
        sets[split]=score;counts[split]=len(cases)
    write(HERE/'gate_transfer.json',dict(tasks=counts,arms=sets,controlled=controls))
    print(sets,controls)
if __name__=='__main__':run()
