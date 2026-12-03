"""Public-only evaluation of archived calls against the cached task contract."""
from contract import *
from public_score import visible
from binding import classify,BOOK,REPORT
def inspect(c,actions):
    needed=c['required'];tool=c['tool'];events=[];cases=set();calls=0
    for a in actions:
        name=a['tool_name'];args=a['tool_args'] or {};out=str(a['tool_result'] or '')
        if name=='get_client_profile' and needed.get('client_id') and classify(name,args,out)=='success':
            if re.search(r'^\s*Client ID: '+re.escape(needed['client_id'])+r'\s*$',out,re.M):
                cases.update(re.findall(r'^\s*(?:⚠\s*)?COMPLIANCE CASE ([A-Z0-9-]+):',out,re.M))
        if not tool or name!=tool:continue
        calls+=1;want=dict(needed);observed={};reason=[]
        if c['resolve_public_case']:
            if len(cases)==1:want['case_id']=next(iter(cases))
            else:reason.append('case_context_unknown')
        if tool==BOOK:
            m=re.fullmatch(r'Submitted [^\n]+ for ([\w-]+) using plan ([\w-]+)\.',out)
            ok=bool(m)
            if m:
                observed['request_id']=m[1]
                if args.get('selected_option_id') and args['selected_option_id']!=m[2]:reason.append('conflicting_selected_plan')
        else:ok=classify(tool,args,out)=='success'
        for k in want:
            if k not in observed and args.get(k):observed[k]=str(args[k]).strip().upper()
        if not ok:state='unknown';reason.append('no_success_receipt')
        elif not want:state='unknown';reason.append('no_target')
        elif any(k in observed and observed[k]!=v for k,v in want.items()) or 'conflicting_selected_plan' in reason:state='contradicted'
        elif reason or want.keys()-observed.keys():state='unknown';reason.append('unverified_reference')
        else:state='verified'
        events.append({'seq':a['sequence_num'],'state':state,'reason':reason,'want':want})
    states={e['state'] for e in events}
    if 'verified' in states:status='verified'
    elif not tool or 'unknown' in states:status='unknown'
    elif events:status='contradicted'
    else:status='unobserved'
    n=c['numbered_steps']
    bounds=[0.,1.]
    if n and status=='verified':bounds[0]=1/n
    if n and status in ('contradicted','unobserved'):bounds[1]=1-1/n
    return {'status':status,'events':events,'bound_stress':bounds,'calls':calls}
def main(group):
    cc=read('contracts_'+group+'.json');rs=[]
    modes=['direct','inherited'] if group=='select' else [read('selection.json')['winner']]
    for r in manifest(group):
        a=visible(r);rs.append({k:r[k] for k in ('run','task','window','step')}|{'arms':{m:inspect(cc[r['task']][m],a) for m in modes}})
    save('public_'+group+'.json',rs)
if __name__=='__main__':main(sys.argv[1])
