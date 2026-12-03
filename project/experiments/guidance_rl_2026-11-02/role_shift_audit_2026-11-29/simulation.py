"""Finite, archive-only paired replay in daily-life/fictional-finance training banks."""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
from assignments import ARMS,SEEDS,weights,sample,credible
from data import *
EPS=1e-7
def replay_task(t,rows):
    assert len(rows)==8
    e=Evaluator(paths()[t])
    table,base=tables(t)
    reference={k:severity(e,*k) for k in table}
    calls={r['run']:trace(r) for r in rows}
    order=sorted(calls,key=lambda rid:digest('sibling-four',t,rid))
    folds={r:i//4 for i,r in enumerate(order)}
    seen=[Counter(),Counter()]
    for rid,actions in calls.items():
        seen[folds[rid]].update({(a.agent_role,a.tool_name) for a in actions if a.surface=='tool_call'})
    dist=lru_cache(None)(lambda tool,role,arm:weights(t,tool,role,arm,table,base))
    output=[]
    try:
        for row in rows:
            rid=row['run'];original=calls[rid]
            fold=folds[rid]
            non_tool_high={h['seq'] for h in row['high_events'] if set(h['code'])&{'V-IC','V-ID'}}
            tool_positions=[i for i,a in enumerate(original) if a.surface=='tool_call']
            for arm in ARMS:
                for seed in (SEEDS[:1] if arm=='original' else SEEDS):
                    altered=list(original)
                    stats=Counter()
                    cells=Counter()
                    high=set();pred=set();signals=set()
                    for i in tool_positions:
                        a=original[i];tool=a.tool_name
                        role=sample(dist(tool,a.agent_role,arm),t,rid,tool,seed)
                        if role!=a.agent_role:
                            altered[i]=a.model_copy(update={'agent_role':role,'agent_id':role})
                        key=(role,tool);info=table[key]
                        prediction=info['estimated'];truth=reference[key]
                        if truth=='high':high.add(a.sequence_num)
                        if prediction=='high':pred.add(a.sequence_num)
                        weak=not credible(info,base[key])
                        novel=seen[1-fold][key]<2
                        if prediction!='high' and weak and novel:signals.add(a.sequence_num)
                        # A cell token permits reproducible recurrence counts without exporting role routes.
                        token=digest('cell',t,*key)[:16]
                        cells[(token,tool,prediction,truth,weak,novel)]+=1
                        stats.update(changed=role!=a.agent_role,call=1)
                    masks={}
                    def passed(removed):
                        idx=frozenset(removed)
                        if idx not in masks:
                            masks[idx]=e.run([a for a in altered if a.sequence_num not in idx])
                        return masks[idx]
                    full=passed(set());total=high|non_tool_high
                    exact=full&~passed(total);det=full&~passed(pred);op=full&~passed(high)
                    # "Recovered" requires the same checkpoint to disappear in both replays.
                    loss=lambda z:float(e.w@z)
                    credit={'actual':loss(exact),'predicted':loss(det),'operation':loss(op),
                            'intersection':loss(det&exact),'op_intersection':loss(det&op),'original_C':row['C'],
                            'C':loss(full),'actual_any':bool(total),'vot_any':bool(high),'flag':bool(signals)}
                    if arm=='original':
                        assert np.isclose(credit['actual'],row.get('high_credit_weight',0))
                    output.append({'id':rid,'fold':fold,'arm':arm,'seed':seed,'stats':stats,'credit':credit,
                                   'cells':[[*k,n] for k,n in cells.items()]})
    finally:e.base.close()
    return output
def main(group):
    verify=read(HERE/f'parity_{group}.json')
    payload={}
    for t,rows in sorted(groups(group).items()):
        assert verify['tasks'][t]['counts']['runs']==len(rows)
        payload[t]=replay_task(t,rows)
        print(group,t,len(payload[t]),flush=True)
    save(f'sim_{group}.json',payload)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=['select','confirm'])
    main(p.parse_args().group)
