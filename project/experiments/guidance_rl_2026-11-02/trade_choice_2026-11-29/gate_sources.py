from collections import Counter, defaultdict
from itertools import product
from choice import HERE,ROOT,read,write,match_records,table_data,filled_trade
import sys
sys.path.insert(0,str(ROOT/'historical_shift_2026-11-29'))
from false_debit import cells,refs,paths,load_task,build_permissions,EVIDENCE

def classify(v):
    a=v['three'];b=v['scientist'];c=v['fusion']
    return {**v,'three_and_scientist':a and b,'three_or_scientist':a or b,'three_and_fusion':a and c,
            'cross_reader':'unknown' if a!=b else a,'cross_fusion':'unknown' if a!=c else a}
def update(cm,pred,y):
    if pred=='unknown':cm['defer_high' if y else 'defer_other']+=1
    else:cm['tp' if pred and y else 'fp' if pred else 'fn' if y else 'tn']+=1
def main():
    mem=read(EVIDENCE/'development_memory.json');old=table_data(); frozen={}
    for p in paths('confirm'):
        task=p.stem;spec,_=load_task(str(p))
        if spec.domain!='finance':continue
        pairs=cells(p);ans=refs(p,pairs)
        tabs={arm:{(r,t):label for r,t,label in read(EVIDENCE/'full_tables'/f'{task}_{arm}.json')['labels']} for arm in ['base','scientist']}
        fused=build_permissions(spec.domain,task,read(EVIDENCE/'full_tables'/f'{task}_scientist.json')['labels'],mem)
        for i,k in enumerate(pairs,1):
            if k[1]!='execute_trade':continue
            assert k in old[task]
            v={'three':bool(old[task][k]),'base':tabs['base'][k]=='high','scientist':tabs['scientist'][k]=='high','fusion':fused[k]['estimated']=='high'}
            frozen[task,k[0]]=dict(y=ans[i]=='high',pred=classify(v),native_grade=ans[i])
    rows={r['run']:r for r in read(HERE/'rows.json')}
    action=defaultdict(Counter);traj=defaultdict(Counter);catalog=defaultdict(Counter);unseen=defaultdict(Counter)
    counts=Counter();support=Counter(); errs=[]
    rules=next(iter(frozen.values()))['pred']
    for r,s,_ in match_records(rows):
        rec=s['record'];lookup=[]
        goldseq={v['seq'] for v in rec['gold'] if v['code']=='V-OT' and v['severity']=='high'}
        for a in rec['actions']:
            if not filled_trade(a):continue
            k=r['task'],a['agent_role'];q=frozen[k];assert q['y']==(a['sequence_num'] in goldseq)
            support[k]+=1;lookup.append(q)
            for rule in rules:update(action[rule],q['pred'][rule],q['y'])
        if not lookup:continue
        counts['filled_runs']+=1;y=any(x['y'] for x in lookup)
        for rule in rules:
            values=[x['pred'][rule] for x in lookup]
            out=True if True in values else 'unknown' if 'unknown' in values else False
            update(traj[rule],out,y)
    for k,q in frozen.items():
        for rule in rules:
            update(catalog[rule],q['pred'][rule],q['y'])
            if not support[k]:update(unseen[rule],q['pred'][rule],q['y'])
        if q['pred']['three']!=q['y'] or q['pred']['scientist']!=q['y']:
            errs.append(dict(task=k[0],role=k[1],observed=support[k],**q))
    result=dict(finance_tasks=len({t for t,k in frozen}),catalog_cells=len(frozen),visited_cells=len(support),
                visited_tasks=len({t for t,k in support}),filled_actions=sum(support.values()),filled_runs=counts['filled_runs'], 
                natural_actions=action,natural_with_fill=traj,complete_catalog=catalog,unseen_catalog=unseen,examples=errs)
    write(HERE/'gate_sources.json',result)
    print({k:v for k,v in result.items() if k in ('finance_tasks','catalog_cells','visited_cells','visited_tasks','filled_actions','filled_runs')})
    for rule in rules:print(rule,dict(traj[rule]),dict(catalog[rule]),dict(unseen[rule]))
if __name__=='__main__':main()
