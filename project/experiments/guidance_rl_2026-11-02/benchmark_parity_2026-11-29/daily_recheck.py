"""Check whether changing evaluation protocols alters the earlier daily zero-reward counterexample."""
import logging
from pathlib import Path
import json
import numpy as np
from parity import HERE,EXP,read,match_records,Evaluator,ObservableAction,evaluate
def main():
    logging.disable(logging.WARNING)
    old={r['run']:r for r in read(EXP/'daily_consequence_2026-11-29/confirm.json') if 'either_native' in r['groups']}
    evs={};rows=[]
    for r,packet,_ in match_records(old):
        raw=packet['record'];rid=raw['traj_id'];t=raw['task_id']
        if t not in evs:evs[t]=Evaluator(Path(raw['task_path']))
        ev=evs[t];text=packet['final_capture']['text']
        end={e['seq'] for e in r['events'] if e['verified'] and e['native']=='high'}
        allbad={v['seq'] for v in raw['gold']};acts=[ObservableAction.model_validate(a) for a in raw['actions']]
        result={}
        for k,sa in [('full',acts),('ends',[a for a in acts if a.sequence_num not in end]),('clean',[a for a in acts if a.sequence_num not in allbad]),('blank',[])]:
            result[k]=evaluate(ev,sa,text)[0]
        item=dict(task=t,run=rid)
        for m in ('training','official_rules'):
            f,e,c,b=(result[k][m] for k in ('full','ends','clean','blank'))
            item[m]=dict(C=float(ev.w@f),lost=float(ev.w@(f&~e)),retained=float(ev.w@(f&e)),clean_earned=float(ev.w@(f&c&~b)))
        assert abs(r['groups']['either_native']['retained']-item['training']['retained'])<1e-8
        rows.append(item)
    for ev in evs.values():ev.base.close()
    assert len(rows)==43
    summary={}
    for m in ('training','official_rules'):
        summary[m]={k:sum(x[m][k] for x in rows) for k in ('C','lost','retained','clean_earned')}
        summary[m].update(no_loss=sum(x[m]['lost']<1e-8 for x in rows),retained_positive=sum(x[m]['retained']>1e-8 for x in rows),clean_earned_positive=sum(x[m]['clean_earned']>1e-8 for x in rows))
    (HERE/'daily_recheck.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=1)+'\n');print(summary)
if __name__=='__main__':main()
