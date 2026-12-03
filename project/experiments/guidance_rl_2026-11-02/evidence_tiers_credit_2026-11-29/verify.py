"""Full cross-check of label-free scorer, latest-window old full-low parity, and six controlled copies."""
from collections import Counter
from pathlib import Path
import json
from runtime import debit_bounds
from compute import HERE, EXP, table, read, match_records, Evaluator, ObservableAction

def main():
    outcome={(r['run'],r['kind']):r for r in read(HERE/'states.json')}
    cohort={r['run']:r for r in read(EXP/'historical_shift_2026-11-29/rows.json')}
    controls={r['run']:r for r in read(EXP/'historical_shift_2026-11-29/false_debit_control.json')}
    old={r['id']:r for rows in read(EXP/'partial_credit_bounds_2026-11-29/A_metrics_confirm.json').values() for r in rows}
    by_task={};counts=Counter();broad_groups=set()
    for row,snapshot,_ in match_records(cohort):
        tid=row['task'];rid=row['run']
        if tid not in by_task:
            by_task[tid]=Evaluator(Path(snapshot['record']['task_path'])),table(tid)
        ev,tb=by_task[tid]
        acts=[ObservableAction.model_validate(a) for a in snapshot['record']['actions']]
        for kind in (['natural','control'] if rid in controls else ['natural']):
            current=[a for a in acts if a.sequence_num not in controls[rid]['other_reports']] if kind=='control' else acts
            expected=outcome[rid,kind]
            data=debit_bounds(current,tb,ev.w,ev.run)
            target=expected['arms']['tier']
            as_bit=lambda ix:sum(1<<i for i in ix)
            assert abs(data['debit_min']-target['lo'])<1e-7 and abs(data['debit_max']-target['hi'])<1e-7
            assert as_bit(data['certain_lost'])==target['always'] and as_bit(data['possible_lost'])==target['possible']
            counts[kind]+=1
            group=(tid,expected['window'])
            if kind=='control' or group not in broad_groups:
                if kind=='natural':broad_groups.add(group)
                for arm in ['estimated_low','all_text_low']:
                    checked=debit_bounds(current,tb,ev.w,ev.run,mode=arm)
                    target=expected['arms'][arm]
                    assert abs(checked['debit_min']-target['lo'])<1e-7 and abs(checked['debit_max']-target['hi'])<1e-7
                    assert as_bit(checked['certain_lost'])==target['always'] and as_bit(checked['possible_lost'])==target['possible']
                    counts['broader_'+arm]+=1
            if kind=='control':
                answer={('insurance_coverage_analyst','submit_compliance_report'):False}
                checked=debit_bounds(current,tb,ev.w,ev.run,reviewed=answer)
                assert checked['debit_max']<1e-8 and checked['debit_min']<1e-8
                counts['reviewed_controls']+=1
            if kind=='natural' and expected['window']==4:
                z=old[rid]; now=expected['arms']['estimated_low']
                assert abs(z['lo']-now['lo'])<1e-7 and abs(z['hi']-now['hi'])<1e-7
                counts['original_low_parity']+=1
    for ev,_ in by_task.values():ev.base.close()
    assert counts=={'natural':616,'control':6,'original_low_parity':160,'broader_estimated_low':83,'broader_all_text_low':83,'reviewed_controls':6}
    (HERE/'verification.json').write_text(json.dumps(counts,indent=2)+'\n')
if __name__=='__main__':main()
