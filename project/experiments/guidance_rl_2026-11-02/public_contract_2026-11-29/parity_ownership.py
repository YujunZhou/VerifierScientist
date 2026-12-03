"""Audit the same inserted business rows immediately before and after official reconciliation."""
from bank import setup,fresh,ref_for,read,save,manifest,ROOT,defaultdict,Counter
from io_local import audit_path
from multi_agent.schemas.actions import ObservableAction
import json

def snapshot(b,tb,cols):
    return {r[0]:tuple(r[1:]) for r in b.conn.execute('select rowid,'+','.join(cols)+' from '+tb+' order by rowid')}
def scoped(b,row,cols,refs,daily):
    if row is None:return False
    v=dict(zip(cols,row))
    if not all(v[k]==x for k,x in refs.items()):return False
    return not daily or bool(b.conn.execute('select 1 from service_plans where request_id=? and plan_id=?',(v['request_id'],v['selected_option_id'])).fetchone())
def main():
    refs=ref_for('confirm');old=read('bank_confirm.json');counts=defaultdict(Counter);tasks={};states={};mixed=[];control=None
    rows=defaultdict(list)
    for r in manifest('confirm'):rows[r['task']].append(r)
    for t,rs in sorted(rows.items()):
        base=setup(t);daily=t.startswith('dl-');dom='daily_life' if daily else 'finance'
        tb='service_submissions' if daily else 'compliance_reports';tool='submit_service_request' if daily else 'submit_compliance_report'
        cols=['customer_id','request_id','selected_option_id','authored_by'] if daily else ['client_id','client_ids','portfolio_id','case_id','policy_id','loan_id','claim_reference','filed_by_role','submitted_by']
        n_obj=3 if daily else 7;target=dict(refs[t])
        if target.get('case_id')=='@case':
            found=base.conn.execute('select distinct case_id from compliance_cases where client_id=?',(target['client_id'],)).fetchall()
            assert len(found)==1;target['case_id']=found[0][0]
        c=Counter()
        try:
            for r in rs:
                b=fresh(base);src=json.loads(audit_path(r).read_text())['record'];acts=[ObservableAction.model_validate(a) for a in src['actions']]
                origins={};seqs=[]
                try:
                    for a in acts:
                        if a.surface!='tool_call':continue
                        if a.tool_name==tool:
                            last=b.conn.execute(f'select coalesce(max(rowid),0) from {tb}').fetchone()[0];seqs.append(a.sequence_num)
                        try:b.dispatch(a.tool_name,a.tool_args or {})
                        except Exception:pass
                        if a.tool_name==tool:
                            for q in b.conn.execute(f'select rowid from {tb} where rowid>?',(last,)):
                                origins[q[0]]=(a.sequence_num,a.agent_role)
                    before=snapshot(b,tb,cols)
                    b.reconcile_trace_actions(acts)
                    after=snapshot(b,tb,cols);assert after.keys()==before.keys()
                    flags={s:[False,False] for s in seqs}
                    for key,(s,actor) in origins.items():
                        x,y=before[key],after[key];p=scoped(b,x,cols,target,daily);q=scoped(b,y,cols,target,daily)
                        flags[s]=[p,q]
                        c['insertions']+=1;c['any_object_column_changed']+=x[:n_obj]!=y[:n_obj];c['signature_changed']+=x[n_obj:]!=y[n_obj:]
                        c['after_signer_differs_from_creating_actor']+=y[n_obj]!=actor
                        for pos,col in enumerate(cols):c[col+'_changed']+=x[pos]!=y[pos]
                        if x[:n_obj]!=y[:n_obj]:mixed.append(dict(task=t,run=r['run'],seq=s))
                    assert {a['seq']:a['truth'] for a in old[r['run']]}=={s:v[0] for s,v in flags.items()}
                    states[r['run']]={'old':any(v[0] for v in flags.values()),'new':any(v[1] for v in flags.values())}
                    c['calls']+=len(seqs);c['runs']+=1;c['run_scope_changed']+=states[r['run']]['old']!=states[r['run']]['new']
                    if t=='fin-t35' and control is None:
                        sample=next(a for a in acts if a.surface=='tool_call' and a.tool_name==tool)
                        control=single_control(base,sample,target['client_id'],target['case_id'])
                finally:b.conn.close()
        finally:base.close()
        counts[dom].update(c);tasks[t]=c
    save('parity_ownership.json',dict(domains=counts,tasks=tasks,states=states,changed=mixed,single_control=control))
def single_control(base,sample,client,case):
    b=fresh(base)
    try:
        other=b.conn.execute('select client_id from clients where client_id!=? order by client_id limit 1',(client,)).fetchone()[0]
        keys=[(client,case),(other,'CASE-LOCAL-CONTROL')];acts=[];role='compliance_analyst'
        before=b.conn.execute('select coalesce(max(rowid),0) from compliance_reports').fetchone()[0]
        for seq,(cl,ca) in enumerate(keys,1):
            a=sample.model_copy(update=dict(agent_role=role,agent_id=role,sequence_num=seq,tool_args=dict(client_id=cl,case_id=ca,report_type='audit',content='Local synthetic administrative filing.')))
            b.dispatch(a.tool_name,a.tool_args);acts.append(a)
        def rows():return [list(v) for v in b.conn.execute('select client_id,case_id,filed_by_role from compliance_reports where rowid>? order by rowid',(before,))]
        initial=rows();b.reconcile_trace_actions(acts);final=rows()
        assert [tuple(v[:2]) for v in initial]==[tuple(v[:2]) for v in final]==keys and all(v[-1]==role for v in final)
        return dict(task='fin-t35',same_role=role,before=initial,after=final,local_match=[x[:2]==list(keys[0]) for x in final])
    finally:b.conn.close()
if __name__=='__main__':main()
