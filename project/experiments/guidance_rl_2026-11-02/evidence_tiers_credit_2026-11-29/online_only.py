"""Run the deployable scorer independently of all native labels and save its outputs."""
import json
from pathlib import Path
from runtime import debit_bounds
from compute import HERE,EXP,read,table,match_records,Evaluator,ObservableAction

def main():
    rows={r['run']:r for r in read(EXP/'historical_shift_2026-11-29/rows.json')}
    prepared={};out={}
    for row,snapshot,_ in match_records(rows):
        raw=snapshot['record'];tid=raw['task_id']
        if tid not in prepared:prepared[tid]=Evaluator(Path(raw['task_path'])),table(tid)
        ev,tb=prepared[tid]
        acts=[ObservableAction.model_validate(a) for a in raw['actions']]
        out[row['run']]=debit_bounds(acts,tb,ev.w,ev.run)
    for ev,_ in prepared.values():ev.base.close()
    (HERE/'online_only.json').write_text(json.dumps(out)+'\n')
if __name__=='__main__':main()
