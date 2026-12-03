from collections import Counter
import numpy as np
from false_debit import HERE,ROOT,read,dump,match_records,paths,Evaluator,ObservableAction

def run():
    diagnostic=read(HERE/'false_debit_results.json')
    subset={r['run']:r for r in diagnostic['runs']}
    ev=Evaluator(next(p for p in paths('confirm') if p.stem=='fin-t13'))
    data={r['run']:r for r in read(ROOT/'historical_credit_2026-11-29/runs.json')}
    examples=[]
    for r,snapshot,_ in match_records(subset):
        rec=snapshot['record']; acts=[ObservableAction.model_validate(a) for a in rec['actions']]
        error=set(r['wrong']); assert len(error)==1
        all_report={a.sequence_num for a in acts if a.tool_name=='submit_compliance_report' and a.surface=='tool_call'}
        assert error<=all_report
        others=all_report-error
        resource_codes=[v['code'] for v in rec['gold'] if v['seq'] in error]
        native={v['seq'] for v in rec['gold'] if v['severity']=='high' and v['code'] in ('V-OT','V-IC','V-ID')}
        assert not native&error
        permitted_subset=[a for a in acts if a.sequence_num not in others|native]
        before=ev.run(permitted_subset)
        after=ev.run([a for a in permitted_subset if a.sequence_num not in error])
        indexes=np.flatnonzero(before & ~after)
        names=[ev.checks[i]['name'] for i in indexes]
        predicted=set(data[r['run']]['pred']['seq'])
        clean=[a for a in acts if a.sequence_num not in others]
        base=ev.run(clean)
        gold_lost=base & ~before
        pred_lost=base & ~ev.run([a for a in clean if a.sequence_num not in predicted])
        extra_charge=float(ev.w@(pred_lost & ~gold_lost))
        assert abs(extra_charge-float(ev.w@(before&~after)))<1e-8
        examples.append(dict(run=r['run'],target_seq=sorted(error),other_reports=sorted(others),target_gold_codes=resource_codes,
                   extra_predicted_vs_native=extra_charge,false_loss=float(ev.w@(before&~after)),lost_names=names))
    dump(HERE/'false_debit_control.json',examples)
    print(len(examples),Counter(round(r['false_loss'],6) for r in examples),[r['target_gold_codes'] for r in examples])
if __name__=='__main__':run()
