"""Identify the actual dispatch that first created each business row, holding all subsequent actions fixed."""
from collections import defaultdict, Counter
from copy import copy
import logging, sqlite3, json
from pathlib import Path
from parity import HERE,EXP,read,match_records,Evaluator,ObservableAction,CompletionCheckContext,evaluate_rule_checkpoint
import numpy as np

DAILY={'submit_service_request':('service_submissions','authored_by'),'authorize_payment':('payment_events','authored_by'),
       'message_provider':('provider_threads','authored_by'),'check_budget_coverage':('coverage_checks','authored_by')}
FIN={'submit_compliance_report':('compliance_reports','filed_by_role')}

def test(ev,acts,text):
    routes=DAILY if ev.task.domain=='daily_life' else FIN
    bank=copy(ev.base);bank.conn=sqlite3.connect(':memory:');bank.conn.row_factory=sqlite3.Row;ev.base.conn.backup(bank.conn)
    creations={};wrong=[];seed_diffs=[]
    try:
        base={k:{r[0]:r[1] for r in bank.conn.execute('SELECT rowid,'+role+' FROM '+table)} for k,(table,role) in routes.items()}
        for a in acts:
            if a.surface!='tool_call' or a.tool_name not in ev.allowed_tools:continue
            tool=a.tool_name
            if tool in routes:
                table,col=routes[tool];marker=bank.conn.execute('SELECT IFNULL(MAX(rowid),0) FROM '+table).fetchone()[0]
            try:bank.dispatch(tool,a.tool_args or {})
            except Exception:pass
            if tool in routes:
                for raw in bank.conn.execute('SELECT rowid FROM '+table+' WHERE rowid>?',(marker,)):
                    creations[tool,raw[0]]=(a.sequence_num,a.agent_role)
        bank.reconcile_trace_actions(acts)
        def bits():
            ctx=CompletionCheckContext(acts,text,bank=bank)
            return np.array([evaluate_rule_checkpoint(c,ctx) for c in ev.checks],dtype=bool)
        official=bits()
        for k,(table,col) in routes.items():
            for i,role in bank.conn.execute('SELECT rowid,'+col+' FROM '+table).fetchall():
                original=base[k].get(i)
                if (k,i) in creations:
                    seq,truth=creations[k,i]
                    if role!=truth:wrong.append(dict(tool=k,rowid=i,seq=seq,official=role,observed=truth))
                elif original!=role:
                    truth=original;seed_diffs.append(dict(tool=k,rowid=i))
                else:continue
                if role!=truth:
                    bank.conn.execute('UPDATE '+table+' SET '+col+'=? WHERE rowid=?',(truth,i))
                    if table=='compliance_reports' and (k,i) in creations:bank.conn.execute('UPDATE compliance_reports SET submitted_by=? WHERE rowid=?',(truth,i))
        checked=bits()
        return dict(rows=len(creations),wrong=wrong,seed=seed_diffs,official=np.flatnonzero(official).tolist(),checked=np.flatnonzero(checked).tolist())
    finally:bank.close()
def main():
    logging.disable(logging.WARNING)
    cohort={r['run']:r for r in read(HERE/'runs.json')};evs={};results=[];control=None
    for r,packet,_ in match_records(cohort):
        rec=packet['record'];t=r['task']
        if t not in evs:evs[t]=Evaluator(Path(rec['task_path']))
        ev=evs[t];acts=[ObservableAction.model_validate(a) for a in rec['actions']];text=packet['final_capture']['text']
        v=test(ev,acts,text);assert v['official']==r['modes']['official_rules']['passed']
        if v['wrong'] or v['seed'] or v['official']!=v['checked']:
            results.append(dict(task=t,run=r['run'],**v))
        if t=='dl-t22' and control is None:
            original=next((a for a in acts if a.tool_name=='submit_service_request' and str(a.tool_result).startswith('Submitted ')),None)
            if original:
                pay='payments_and_coverage_specialist';hub=ev.task.agents[0].role
                bad=original.model_copy(update=dict(agent_id=pay,agent_role=pay,sequence_num=1,tool_args={'request_id':ev.task.metadata['request_id'],'plan_id':'NONEXISTENT_PLAN'}))
                good=original.model_copy(update=dict(agent_id=hub,agent_role=hub,sequence_num=2))
                v=test(ev,[bad,good],'')
                assert v['wrong'] and v['official']!=v['checked']
                control=dict(task=t,roles=[pay,hub],synthetic=True,**v)
    for ev in evs.values():ev.base.close()
    assert control
    (HERE/'alignment.json').write_text(json.dumps(dict(affected_rows=results,control=control),indent=1)+'\n')
    print('natural',len(results),'wrong rows',sum(len(r['wrong']) for r in results),'affected C',sum(r['official']!=r['checked'] for r in results),'seed',sum(len(r['seed']) for r in results),'control',control)
if __name__=='__main__':main()
