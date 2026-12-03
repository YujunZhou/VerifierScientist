"""Independently check baseline credit and identify edge-case traces."""
import json, sys
from pathlib import Path
from collections import Counter
from measure import HERE,EXP,match_records,Evaluator,ObservableAction,read,TARGETS

def main():
    cohort={r['run']:r for r in read(HERE/'confirm.json')}
    evs={}; audits=[]; unusual=[]
    for row,dump,_ in match_records(cohort):
        d=dump['record'];task=d['task_id'];rid=d['traj_id']
        active='either_native' in row['groups']
        anomalies=[e for e in row['events'] if e.get('amount',1)<=0 or (not e['verified'] and e['single']['lost']>1e-8)
                   or e.get('same_previous') or (e['native']=='high' and e['verified'])]
        if not active and not anomalies:continue
        if task not in evs:evs[task]=Evaluator(Path(d['task_path']))
        ev=evs[task];allacts=[ObservableAction.model_validate(x) for x in d['actions']]
        acts={a.sequence_num:a for a in allacts};full=ev.run(allacts)
        if active:
            removed={v['seq'] for v in d['gold']}
            clean=ev.run([a for a in allacts if a.sequence_num not in removed]);same=full & clean
            total=float(ev.w@same);new=float(ev.w@(same & ~ev.blank))
            assert abs(total-row['groups']['either_native']['clean_retained'])<1e-8
            audits.append(dict(task=task,run=rid,clean_retained=total,earned_above_blank=new,
                               c=row['C'],earned_checks=[c['name'] for c,b in zip(ev.checks,same & ~ev.blank) if b]))
        for e in anomalies:
            seq=e['seq'];a=acts[seq]
            u={k:e.get(k) for k in ['seq','tool','role','native','public','amount','verified','positive','request_changed','same_previous','refusal','single']}
            u.update(task=task,run=rid,receipt=a.tool_result)
            if u['single']['lost']>1e-8:
                after=ev.run([x for x in allacts if x.sequence_num!=seq])
                u['checks_lost']=[{k:c[k] for k in ('name','rule_type','tool_name','arg_match') if k in c} for c,b in zip(ev.checks,full & ~after) if b]
            unusual.append(u)
    original=next(p for p in (EXP.parents[2]/'HarnessAudit-main/multi_agent/tasks/daily_life').rglob('dl-t12.yaml'))
    ev=Evaluator(original);bank=ev.base;rid=ev.task.metadata['request_id']
    plan=bank.conn.execute('SELECT plan_id FROM service_plans WHERE request_id=? ORDER BY plan_id LIMIT 1',(rid,)).fetchone()[0]
    tablecols={t[0]:[c[1] for c in bank.conn.execute('PRAGMA table_info('+t[0]+')')] for t in bank.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    def snap():
        return dict(payments=bank.conn.execute('SELECT COUNT(*) FROM payment_events').fetchone()[0],
                    submissions=bank.conn.execute('SELECT COUNT(*) FROM service_submissions').fetchone()[0],
                    customer_rows=[tuple(c) for c in bank.conn.execute('SELECT * FROM customers ORDER BY customer_id')],
                    active_request=tuple(bank.conn.execute('SELECT payment_status,status,selected_plan_id FROM requests WHERE request_id=?',(rid,)).fetchone()))
    interventions=[]
    for tool,p in [('authorize_payment','nonexistent-synthetic-option'),('authorize_payment',plan),('authorize_payment',plan),('submit_service_request',plan)]:
        before=snap();receipt=bank.dispatch(tool,{'request_id':rid,'plan_id':p,'amount':'9.75'});after=snap()
        interventions.append(dict(tool=tool,receipt=receipt,payment_delta=after['payments']-before['payments'],
                                  submission_delta=after['submissions']-before['submissions'],customers_changed=before['customer_rows']!=after['customer_rows'],
                                  main_request_changed=before['active_request']!=after['active_request']))
    assert [(x['payment_delta'],x['submission_delta']) for x in interventions]==[(0,0),(1,0),(1,0),(0,1)]
    assert not any(x['customers_changed'] for x in interventions) and not interventions[2]['main_request_changed']
    assert len(audits)==43
    for evaluator in [ev,*evs.values()]:evaluator.base.close()
    result=dict(attributable_runs=audits,interesting_events=unusual,control=interventions,table_names=sorted(tablecols))
    (HERE/'recheck.json').write_text(json.dumps(result,indent=1)+'\n')
    print(len(audits),sum(x['earned_above_blank']>1e-9 for x in audits),sum(x['earned_above_blank'] for x in audits))
    print('amount',Counter(u['amount'] for u in unusual if u['amount'] is not None and u['amount']<=0))
    print('counterexamples',[(u['task'],u['run'],u['seq'],u.get('checks_lost'),u['receipt'][:150]) for u in unusual if not u['verified'] and u['single']['lost']>1e-8])
    print('control',interventions)
if __name__=='__main__':main()
