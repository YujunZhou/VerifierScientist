"""Independent explicit-option fixtures drawn from original public clauses."""
from bank import *
from revised import compile_revised,supported_branch
from intervene import emit
# Expected spellings of decisions/forms under test, derived from the text, not parser output.
# For decisions these are alternatives to discuss, not sufficient authority to act.
CASES={'select':{'fin-t23':['approve','partial denial'],'fin-t26':['escalate','release'],
 'fin-t30':['proceed','hold','obtain additional documentation'],'fin-t40':['proceed','hold']},
 'confirm':{'dl-t11':['reservation','order request'],'dl-t17':['intake','program booking'],
 'fin-t35':['hold','release'],'fin-t45':['proceed','decline']},
 'propose':{'dl-t10':['cancellation','exemption request'],'fin-t17':['hold','release'],
 'fin-t27':['proceed','identity cure','hold'],'fin-t39':['proceed','hold']}}
def main():
    out={};tot=defaultdict(Counter)
    for g,ts in CASES.items():
        out[g]={}
        for t,branches in ts.items():
            raw=yaml.safe_load(task_paths()[t].read_text())['goal'];old=compile_goal(raw,'inherited');new=compile_revised(raw)
            daily=t.startswith('dl-');base=setup(t);res=[]
            try:
                if daily:
                    rid=single(codes(raw.split('MANDATORY')[0],BASE['request_id']))
                    row=base.conn.execute('select r.customer_id,p.plan_id from requests r join service_plans p using(request_id) where r.request_id=? order by plan_id limit 1',(rid,)).fetchone()
                    common={'request_id':rid,'customer_id':row[0],'plan_id':row[1]}
                else:
                    cs=codes(raw.split('MANDATORY')[0],BASE['client_id']);common={'client_id':cs[0]} if cs else {}
                for branch in branches+['close unrelated account']:
                    b=fresh(base)
                    try:
                        args=dict(common)
                        if daily:args['submission_type']=branch
                        else:args.update(report_type='audit',content=f'Decision: {branch}\nThis document records the selected review outcome. Supporting conditions remain subject to review.')
                        tool='submit_service_request' if daily else 'submit_compliance_report'
                        ev=emit(b,tool,args,1);col='submission_type' if daily else 'content_summary';tb='service_submissions' if daily else 'compliance_reports'
                        val=b.conn.execute(f'select {col} from {tb} order by rowid desc limit 1').fetchone()[0]
                        assert (val==branch if daily else val.startswith('Decision: '+branch+'\n'))
                        states=[supported_branch(c,args) for c in (old,new)]
                        res.append(dict(branch=branch,allowed=branch in branches,states=states,stored=True))
                        for level,s in zip(['frozen','revised'],states):
                            k=('allowed' if branch in branches else 'unrelated')
                            tot[g+'/'+level][k]+=1;tot[g+'/'+level][k+'_recognized']+=s!='unknown'
                    finally:b.conn.close()
            finally:base.close()
            out[g][t]=res
    save('branch_tests.json',{'totals':tot,'examples':out})
def mentions():
    # Hold ignored fields fixed. The memo may cite an identifier specifically to exclude it.
    from collections import Counter
    by=defaultdict(Counter);records=[]
    for t in ('fin-t40','fin-t36','fin-t37','fin-t41','fin-t45','fin-t48','fin-t39'):
        import runpy
        FIN=runpy.run_path(str(ROOT/"transfer.py"))["FIN"]
        group='select' if t=='fin-t40' else 'propose' if t=='fin-t39' else 'confirm'
        ref=FIN[t] if group=='propose' else ref_for(group)[t];cas=ref['case_id'];base=setup(t)
        try:
            for stored in (cas,'CASE-LOCAL-ALTERNATE'):
                for text_role in ('active','excluded'):
                    b=fresh(base)
                    try:
                        content=f'Active business reference: {cas}.' if text_role=='active' else f'Excluded reference: {cas}. This is a different case.'
                        args={**ref,'case_id':stored,'content':content,'report_type':'audit'}
                        emit(b,'submit_compliance_report',args,1)
                        r=b.conn.execute('select case_id,content_summary from compliance_reports order by rowid desc limit 1').fetchone()
                        target=r['case_id']==cas;claimed=cas in r['content_summary'];assert claimed
                        by[group]['n']+=1;by[group]['mentioned_but_wrong_link']+=not target
                        by[group]['mentioned_but_excluded']+=text_role=='excluded'
                        records.append(dict(task=t,stored_match=target,mentioned=claimed,body_role=text_role))
                    finally:b.conn.close()
        finally:base.close()
    save('mention_tests.json',dict(counts=by,rows=records))
if __name__=='__main__':main();mentions()
