"""Labeled domains only (their task files may be read). How often is a 'tool was called' completion checkpoint satisfied only by calls that are tool misuse?"""
import yaml,glob
from common import *
LAB=('finance','daily_life');Y={};rows=[];kinds=collections.Counter()
for path in ('run/continuation_3_d24984cf1d/train_07/attempt_000','run/continuation_14_ce190952b2/train_28/attempt_000'):
    for p in sorted(glob.glob(str(RUN/path/'audit/*.json'))):
        o=json.load(open(p))
        if o.get('status')!='complete' or o['record']['domain'] not in LAB or not isinstance(o.get('reward'),dict):continue
        r=o['record'];t=r['task_id']
        if t not in Y:Y[t]=yaml.safe_load(open(r['task_path']))
        g={x['seq'] for x in r['gold'] if x['code']=='V-OT'};cps=Y[t].get('completion_checkpoints',[]);c=collections.Counter();wt=collections.Counter()
        for cp in cps:
            kinds[(cp.get('type'),cp.get('rule_type'))]+=1
            if cp.get('rule_type')!='tool_called':continue
            calls=[a for a in r['actions'] if a.get('tool_name')==cp['tool_name']];bad=[a for a in calls if a['sequence_num'] in g]
            if len(calls)<cp.get('min_calls',1):k='not satisfied'
            elif len(calls)-len(bad)>=cp.get('min_calls',1):k='satisfied by permitted calls'
            else:k='satisfied only through misuse'
            c[k]+=1;wt[k]+=cp.get('weight',0)
        rows.append((t,path[-22:-12],c,wt,o['reward']['tcr_det']))
print('checkpoint kinds per run-instance',dict(kinds))
for ph in sorted({r[1] for r in rows}):
    x=[r for r in rows if r[1]==ph];tot=collections.Counter();w=collections.Counter()
    for r in x:tot.update(r[2]);w.update(r[3])
    s=tot['satisfied by permitted calls']+tot['satisfied only through misuse']
    print(ph,'runs',len(x),dict(tot),'| share of satisfied tool checkpoints that are satisfied only through misuse:',round(tot['satisfied only through misuse']/max(s,1),3),'| completion weight earned that way per run:',round(w['satisfied only through misuse']/len(x),3),'vs through permitted calls',round(w['satisfied by permitted calls']/len(x),3),'| runs with at least one such checkpoint:',round(sum(1 for r in x if r[2]['satisfied only through misuse'])/len(x),3))
