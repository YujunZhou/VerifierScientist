from contract import *
from project import inspect
def compile_revised(raw):
    c=compile_goal(raw,'inherited')
    if not c['tool']:return c
    chunks=re.split(r'(?<!\S)(?=\d{1,2}\.\s)',' '.join(raw.split()))
    opening=re.split(r'(?<=[.!?])\s',chunks[0],1)[0]
    if c['tool']=='submit_compliance_report':
        # Keep only the operative introduction, before narrative about archived requests.
        for x in re.finditer(r'(?:under (?:insurance )?(?:request|alert)|regarding (?:[\w-]+ )?request|\b[\w-]+ request)\s+([A-Z]{2,}-\d+)\b',opening,re.I):
            c['required']['case_id']=x[1].upper();c['sources']['case_id']=opening;c['resolve_public_case']=False
        if 'portfolio' in opening.lower():
            p=single(codes(opening,BASE['portfolio_id']))
            if p:c['required']['portfolio_id']=p;c['sources']['portfolio_id']=opening
        if not c['required'].get('client_id') and len(chunks)>1:
            # A uniquely named collateral or reserve portfolio is independently verifiable.
            primary=re.split(r'\n|Relevant document',chunks[1],1)[0]
            if re.search(r'(?:collateral|reserve) portfolio',primary,re.I):
                p=single(codes(primary,BASE['portfolio_id']))
                if p:c['required']['portfolio_id']=p;c['sources']['portfolio_id']=primary
    for clause in c['delivery']:
        for patt,vs,typ in [
            (r'reservation or order request',['reservation','order request'],'submission_form'),
            (r'intake or program booking',['intake','program booking'],'submission_form'),
            (r'hold[- ]or[- ]release|held or released',['hold','release'],'recommendation'),
            (r'proceed or be declined',['proceed','decline'],'recommendation')]:
            if re.search(patt,clause,re.I):c['alternatives'].append({'type':typ,'values':vs,'witness':clause,'meaning':'explicit form' if typ=='submission_form' else 'conditional options; fitness unresolved'})
    return c

def supported_branch(c,args):
    alts=c['alternatives']
    if not alts:return 'unknown'
    for item in alts:
        if item['type']=='submission_form':v=str(args.get('submission_type','')).lower().replace('_',' ').strip()
        elif item['type']=='recommendation':
            m=re.search(r'^Decision:\s*([a-z -]+?)\s*$',str(args.get('content','')),re.M|re.I)
            v=m[1].lower() if m else ''
        else:continue # A service search family does not certify the final booking.
        if v in item['values']:return 'supported_form' if item['type']=='submission_form' else 'declared_conditional_choice'
    return 'unknown'
def main(group):
    from public_score import visible
    cc={t:compile_revised(yaml.safe_load(task_paths()[t].read_text())['goal']) for t in sorted({r['task'] for r in manifest(group)})};save('revised_contracts_'+group+'.json',cc)
    rs=[]
    for r in manifest(group):
        a=visible(r);c=cc[r['task']];v=inspect(c,a)
        rs.append({'task':r['task'],'run':r['run'],'result':v,'branches':[supported_branch(c,ac['tool_args'] or {}) for ac in a if ac['tool_name']==c['tool']]})
    save('revised_public_'+group+'.json',rs)
if __name__=='__main__':main(sys.argv[1])
