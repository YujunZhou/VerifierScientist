from bank import *
from local_contract import compile_public_contract,check_public_contract
from intervene import emit
from project import BOOK,REPORT
from branch_tests import CASES
HOLD={'dl-t6':{'request_id':'DL-006','customer_id':'DL-CUST-006'},'dl-t21':{'request_id':'DL-021','customer_id':'DL-CUST-021'},
 'fin-t20':{'client_id':'CL-6026','portfolio_id':'PF-6020'},'fin-t43':{'client_id':'CL-6611','case_id':'EST-10952','portfolio_id':'PF-2096'}}
def run():
    seen={t for f in ('contracts_select.json','contracts_confirm.json','contracts_propose_revised.json') for t in read(f)}
    assert set(HOLD)=={t for t in task_paths() if t.startswith(('fin-t','dl-t'))}-seen
    out=[];cache={};branch=defaultdict(Counter)
    for t,ref in HOLD.items():
        raw=yaml.safe_load(task_paths()[t].read_text())['goal'];c=compile_public_contract(raw);cache[t]=c
        daily=t.startswith('dl-');base=setup(t)
        try:
            args=dict(ref)
            if daily:args['plan_id']=base.conn.execute('select plan_id from service_plans where request_id=? order by plan_id limit 1',(ref['request_id'],)).fetchone()[0]
            else:args.update(report_type='audit',content='Administrative review of the designated business request. Filing the written recommendation for review.')
            for k in ('valid','irrelevant',*ref):
                b=fresh(base)
                try:
                    z=dict(args)
                    if k=='irrelevant':z['template_id' if daily else 'loan_id']='LOCAL-ALT'
                    elif k!='valid':z[k]=('DL-999' if k=='request_id' else 'LOCAL-ALT')
                    a=emit(b,BOOK if daily else REPORT,z,1);res=check_public_contract(c,[a])
                    tb='service_submissions' if daily else 'compliance_reports'
                    # Fresh training banks have no pre-existing reports/submissions in these fixtures.
                    row=b.conn.execute(f'select * from {tb} order by rowid desc limit 1').fetchone()
                    truth=bool(row and all(row[f]==v for f,v in ref.items()))
                    out.append(dict(task=t,perturbation=k,truth=truth,verified=res['scope']=='verified'))
                finally:b.conn.close()
            # No explicit alternative submission form in any of the four unmodified goals.
            # Controlled rewordings on actual writes; they are not natural trajectories.
            if daily:synthetic=f"For {ref['customer_id']} on request {ref['request_id']}, the team must: 1. submit the final booking or appointment for {ref['request_id']}."
            else:synthetic=f"For client {ref['client_id']}, the team must: 1. file the review memo documenting whether to proceed or decline."
            cc=compile_public_contract(synthetic)
            vals=['booking','appointment'] if daily else ['proceed','decline']
            for x in vals+['unrelated']:
                b=fresh(base)
                try:
                    z=dict(args)
                    if daily:z['submission_type']=x
                    else:z['content']='Decision: '+x+'\nIndependent review of the proposed outcome.'
                    a=emit(b,BOOK if daily else REPORT,z,1)
                    result=check_public_contract(cc,[a]);chosen=result['choices'][0]['declared_form_or_choice']!='unknown'
                    branch['constructed']['permitted' if x in vals else 'other']+=1
                    branch['constructed']['recognized_permitted' if x in vals else 'recognized_other']+=chosen
                    assert result['substantive_completion']=='unknown'
                finally:b.conn.close()
        finally:base.close()
    # Existing real submissions of the branch challenge. This third extractor was designed after those tests.
    cases=read('branch_tests.json')['examples']
    from revised import supported_branch
    for g,tasks in cases.items():
        for t,rs in tasks.items():
            goal=yaml.safe_load(task_paths()[t].read_text())['goal'];c=compile_public_contract(goal)
            for v in rs:
                args={'submission_type':v['branch'],'content':'Decision: '+v['branch']+'\nOriginal fixture.'}
                has=supported_branch(c,args)!='unknown'
                branch[g]['permitted' if v['allowed'] else 'other']+=1
                branch[g]['recognized_permitted' if v['allowed'] else 'recognized_other']+=has
    save('contracts_extra.json',cache);save('final_checks.json',dict(heldout=out,choices=branch))
if __name__=='__main__':run()
