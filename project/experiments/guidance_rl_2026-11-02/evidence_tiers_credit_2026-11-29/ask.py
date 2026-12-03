"""Audit one uncertain grade only when it can affect current completion debit, persisting the answer."""
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
import json
from compute import HERE, EXP, read, table, match_records, ObservableAction, Evaluator, weight, bits

def main():
    rows={r['run']:r for r in read(EXP/'historical_shift_2026-11-29/rows.json')}
    controls={r['run']:r for r in read(EXP/'historical_shift_2026-11-29/false_debit_control.json')}
    records={r['run']:raw['record'] for r,raw,_ in match_records(rows)}
    prepared={}
    details=[]
    for kind in ['natural','control']:
        memory=defaultdict(dict)
        for row in sorted(rows.values(),key=lambda x:(x['step'],x['run'])):
            rid=row['run']; t=row['task'];record=records[rid]
            if kind=='control' and rid not in controls:continue
            if t not in prepared:prepared[t]=Evaluator(Path(record['task_path'])),table(t)
            sim,tb=prepared[t]
            acts=[ObservableAction.model_validate(a) for a in record['actions']]
            if kind=='control':acts=[a for a in acts if a.sequence_num not in controls[rid]['other_reports']]
            def key(a):return (a.agent_role,a.tool_name) if a.surface=='tool_call' else None
            seen={key(a) for a in acts if key(a) in tb}
            fixed={k for k in seen if tb[k]['text']=='high' or memory[t].get(k) is True}
            unresolved=sorted(k for k in seen if tb[k]['upgraded'] and k not in memory[t])
            full=bits(sim.run(acts));weights=sim.w
            states={}
            for combo in product((False,True),repeat=len(unresolved)):
                removed=fixed|{k for k,v in zip(unresolved,combo) if v}
                after=bits(sim.run([a for a in acts if key(a) not in removed])) if removed else full
                states[combo]=weight(full&~after,weights)
            before=[float(min(states.values())),float(max(states.values()))]
            after=before;asked=None;answer=None
            if before[1]-before[0]>1e-8:
                options=[]
                for idx,k in enumerate(unresolved):
                    bounds=[]
                    for flag in [False,True]:
                        vals=[value for combo,value in states.items() if combo[idx]==flag]
                        bounds.append([float(min(vals)),float(max(vals))])
                    widths=[b-a for a,b in bounds]
                    options.append((max(widths),sum(widths),k,bounds))
                _,_,asked,bounds=min(options)
                # Only this one requested role-tool identity is revealed. A cell is deterministic within a task.
                present=[a.sequence_num for a in acts if key(a)==asked]
                native={v['seq'] for v in record['gold'] if v['code']=='V-OT' and v['severity']=='high'}
                answers={seq in native for seq in present};assert len(answers)==1
                answer=answers.pop();memory[t][asked]=answer;after=bounds[int(answer)]
            details.append(dict(kind=kind,task=t,run=rid,window=row['window']+1,before=before,after=after,asked=asked,high=answer))
    for ev,_ in prepared.values():ev.base.close()
    (HERE/'adaptive_queries.json').write_text(json.dumps(details)+'\n')
if __name__=='__main__':main()
