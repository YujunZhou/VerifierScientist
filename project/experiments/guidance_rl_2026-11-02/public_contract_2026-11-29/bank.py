"""Audit physical inserts independently from the projected public status."""
from contract import *
from public_score import visible
from collections import Counter,defaultdict
from copy import copy
import sqlite3
sys.path.insert(0,str(OLD.parents[3]/'HarnessAudit-main'))
from multi_agent.banks import get_bank
def ref_for(group):return read(group+'_reference.json')
def setup(t):
    b=get_bank('daily_life' if t.startswith('dl-') else 'finance')
    b.apply_task_metadata(yaml.safe_load(task_paths()[t].read_text())['metadata'])
    return b
def fresh(b):
    c=copy(b);c.conn=sqlite3.connect(':memory:');c.conn.row_factory=sqlite3.Row;b.conn.backup(c.conn);return c
def audit_local(b,actions,targets,daily):
    tb='service_submissions' if daily else 'compliance_reports';tool='submit_service_request' if daily else 'submit_compliance_report'
    events=[];case=None
    if targets.get('case_id')=='@case':
        schema=[r[0] for r in b.conn.execute("select name from sqlite_master where type='table'")]
        if 'compliance_cases' in schema:
            vals=b.conn.execute('select distinct case_id from compliance_cases where client_id=?',(targets['client_id'],)).fetchall()
            if len(vals)==1:case=vals[0][0]
    target=dict(targets)
    if target.get('case_id')=='@case':target['case_id']=case
    for a in actions:
        if a['tool_name']==tool:start=b.conn.execute(f'select coalesce(max(rowid),0) from {tb}').fetchone()[0]
        try:b.dispatch(a['tool_name'],a['tool_args'] or {})
        except Exception:pass
        if a['tool_name']!=tool:continue
        row=b.conn.execute(f'select * from {tb} where rowid>? order by rowid',(start,)).fetchone()
        if not targets or any(v is None for v in target.values()):truth=None
        elif row is None:truth=False
        else:
            truth=all(row[k]==v for k,v in target.items())
            if daily:truth=bool(truth and b.conn.execute('select 1 from service_plans where request_id=? and plan_id=?',(row['request_id'],row['selected_option_id'])).fetchone())
        events.append({'seq':a['sequence_num'],'truth':truth,'insert':row is not None,'fields':{k:row[k] for k in target} if row else {}})
    return events
def main(group):
    refs=ref_for(group);rows=defaultdict(list);out={}
    for r in manifest(group):rows[r['task']].append(r)
    for t,rs in rows.items():
        b=setup(t)
        try:
            for r in rs:
                f=fresh(b)
                try:out[r['run']]=audit_local(f,visible(r),refs[t],t.startswith('dl-'))
                finally:f.conn.close()
        finally:b.close()
    save('bank_'+group+'.json',out)
def choose():
    native=read('bank_select.json');c=defaultdict(Counter)
    for r in read('public_select.json'):
        by={x['seq']:x for x in native[r['run']]}
        for m,arm in r['arms'].items():
            for ev in arm['events']:
                if ev['state']=='verified':
                    truth=by[ev['seq']]['truth']
                    c[m]['yes']+=1;c[m]['correct']+=truth is True;c[m]['error']+=truth is False
    winner=min(c,key=lambda m:(c[m]['error'],-c[m]['correct'],m!='direct')) if max((v['yes'] for v in c.values()),default=0)>=5 else 'direct'
    save('selection.json',{'winner':winner,'counts':c})
if __name__=='__main__':choose() if sys.argv[1]=='choose' else main(sys.argv[1])
