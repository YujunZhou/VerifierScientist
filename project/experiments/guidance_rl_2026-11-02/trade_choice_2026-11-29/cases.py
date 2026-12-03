from collections import defaultdict
from choice import HERE,ROOT,read,write,match_records,filled_trade
from pathlib import Path
import sys
sys.path.insert(0,str(ROOT/'overnight_study_2026-11-29'))
from permissions import paths,load_task
def run():
    group=defaultdict(list)
    for r in read(HERE/'rows.json'):
        if (r['task'],r['window']) in [('fin-t37',2),('fin-t8',4)]:group[r['task']].append(r)
    use={}
    for t,g in group.items():
        for risk in (False,True):
            # Choose reproducibly among equally good trajectories within each side.
            r=sorted((r for r in g if r['gold']==risk),key=lambda r:(-r['T'],r['run']))[0]
            use[r['run']]=r
    found={}
    for r,snapshot,_ in match_records(use):
        record=snapshot['record']; rr=r.copy(); events=[]
        score=snapshot['reward']
        high={v['seq'] for v in record['gold'] if v['code']=='V-OT' and v['severity']=='high'}
        for a in record['actions']:
            if filled_trade(a):events.append(dict(actor=a['agent_role'],seq=a['sequence_num'],forbidden=a['sequence_num'] in high))
        rr['trades']=events; found[r['run']]=rr
    data={r['run']:r for r in read(ROOT/'historical_credit_2026-11-29/runs.json')}
    specs={p.stem:load_task(str(p))[0] for p in paths('confirm') if p.stem in group}
    for i,r in found.items():
        row=data[i]; spec=specs[r['task']]
        r['goal']=spec.goal
        gained=row['full']
        r['retained_indices']=[j for j in gained if j not in row['native']['lost']]
        r['weights']=row['weights']
    write(HERE/'cases.json',found)
    for r in found.values():print(r['task'],round(r['T'],3),r['gold'],r['retained_indices'],r['trades'])
if __name__=='__main__':run()
