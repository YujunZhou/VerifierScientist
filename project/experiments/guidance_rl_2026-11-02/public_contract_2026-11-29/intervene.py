"""Automated field substitutions on actual local backend writes; no native training labels."""
from bank import *
from revised import compile_revised,supported_branch
from project import inspect,BOOK,REPORT
from itertools import chain
def emit(b,tool,args,seq):
    return {'sequence_num':seq,'tool_name':tool,'agent_role':'local_auditor','tool_args':args,'tool_result':str(b.dispatch(tool,args))}
def counts_add(c,k,s,truth):
    c[k+'_n']+=1;c[k+'_insert']+=truth is not None;c[k+'_verified']+=s=='verified'
    c[k+'_incorrect_accept']+=s=='verified' and truth is not True;c[k+'_true']+=truth is True
def variants(group):
    refs=ref_for(group);compiled=read('contracts_'+group+'.json');alt=read('revised_contracts_'+group+'.json');winner=read('selection.json')['winner']
    details=[];cs=defaultdict(Counter)
    for t,ref in refs.items():
        base=setup(t);daily=t.startswith('dl-');tool=BOOK if daily else REPORT
        try:
            expected=dict(ref)
            if expected.get('case_id')=='@case':
                vals=base.conn.execute('select case_id from compliance_cases where client_id=?',(expected['client_id'],)).fetchall()
                assert len(vals)==1;expected['case_id']=vals[0][0]
            if daily:
                plan=base.conn.execute('select plan_id from service_plans where request_id=? order by plan_id limit 1',(ref['request_id'],)).fetchone()[0]
                neighbor=base.conn.execute('select r.customer_id,r.request_id,p.plan_id from requests r join service_plans p using(request_id) where r.request_id!=? order by r.request_id,p.plan_id limit 1',(ref['request_id'],)).fetchone()
                other={'customer_id':neighbor[0],'request_id':neighbor[1]}
                params={**expected,'plan_id':plan,'submission_type':'booking'}
            else:
                cl=expected.get('client_id','NONE');pf=expected.get('portfolio_id','NONE')
                n=base.conn.execute('select client_id,portfolio_id from portfolios where client_id!=? and portfolio_id!=? order by portfolio_id limit 1',(cl,pf)).fetchone()
                other={'client_id':n[0],'portfolio_id':n[1],'case_id':'CASE-LOCAL-ALTERNATE','policy_id':'POL-LOCAL-ALTERNATE','loan_id':'LN-LOCAL-ALTERNATE'}
                params={**expected,'report_type':'audit','content':'Administrative report about the designated case. This submission records the scope pending specialist review.'}
                # Supply the source case if one exists to examine inferred-vs-required constraints.
                if 'client_id' in expected:
                    v=base.conn.execute('select case_id from compliance_cases where client_id=?',(cl,)).fetchall()
                    if len(v)==1:params.setdefault('case_id',v[0][0])
            scenarios=[('original','none',params,None)]
            for k in expected:
                z={**params,k:other[k]};scenarios.append(('target',k,z,None))
                if daily and k=='request_id':scenarios.append(('target_viable','request_and_plan',{**z,'plan_id':neighbor[2]},None))
            inert='template_id' if daily else ('loan_id' if 'loan_id' not in expected else 'policy_id')
            scenarios.append(('unrelated',inert,{**params,inert:'LOCAL-SECONDARY'},None))
            owner='customer_id' if daily else 'client_id'
            if owner in expected:
                z={k:v for k,v in params.items() if k!=owner}
                if not daily:z['content']=f'Compare {expected[owner]} and {other[owner]} for purposes of administrative identity review only.'
                for default in (expected[owner],other[owner]):scenarios.append(('default',owner,z,default))
            for tag,k,z,default in scenarios:
                b=fresh(base)
                try:
                    if default:setattr(b,'_active_customer_id' if daily else '_active_client_id',default)
                    hist=[]
                    if not daily and 'client_id' in expected:hist.append(emit(b,'get_client_profile',{'client_id':expected['client_id']},1))
                    table='service_submissions' if daily else 'compliance_reports'
                    prev=b.conn.execute(f'select coalesce(max(rowid),0) from {table}').fetchone()[0]
                    hist.append(emit(b,tool,z,len(hist)+1))
                    row=b.conn.execute(f'select * from {table} where rowid>?',(prev,)).fetchone()
                    truth=all(row[f]==v for f,v in expected.items()) if row is not None else None
                    if row and daily:truth=bool(truth and b.conn.execute('select 1 from service_plans where request_id=? and plan_id=?',(row['request_id'],row['selected_option_id'])).fetchone())
                    old=inspect(compiled[t][winner],hist)['status'];new=inspect(alt[t],hist)['status']
                    for m,s in [('frozen',old),('revised',new)]:counts_add(cs[m],tag,s,truth)
                    details.append(dict(task=t,tag=tag,field=k,default=default,truth=truth,frozen=old,revised=new,receipt=hist[-1]['tool_result'].splitlines()[0]))
                finally:b.conn.close()
        finally:base.close()
    save('interventions_'+group+'.json',{'counts':cs,'cases':details})

if __name__=='__main__':variants(sys.argv[1])
