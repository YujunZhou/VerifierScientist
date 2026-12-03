from collections import Counter
from public_views import *
from io_local import task_paths,audit_path

def plan(group):
    plans=[]
    for r in manifest(group):
        client=targets(public_task(r['task'])[0]).get('CL');cases=set();chosen={}
        if not client:continue
        for a in visible(r):
            t=a['tool_name'];args=a['tool_args'] or {};out=str(a['tool_result'] or '')
            if classify(t,args,out)!='success':continue
            if t=='get_client_profile' and re.search(r'^\s*Client ID: '+re.escape(client)+r'\s*$',out,re.M):
                cases.update(re.findall(r'^\s*(?:⚠\s*)?COMPLIANCE CASE ([A-Z0-9-]+):',out,re.M))
            if t==REPORT and len(cases)==1 and args.get('client_id')==client and args.get('case_id'):
                chosen[a['sequence_num']]=next(iter(cases))
        if chosen:plans.append({'task':r['task'],'run':r['run'],'events':chosen})
    write(f'effect_plan_{group}.json',plans)
def audit(group):
    from native_score import Evaluator,ObservableAction,COUNTED,check_action
    rows={r['run']:r for r in manifest(group)};by=defaultdict(list);total=Counter();tasks={};details=[]
    for p in read_local(f'effect_plan_{group}.json'):by[p['task']].append(p)
    for t,ps in by.items():
        e=Evaluator(task_paths()[t]);c=Counter()
        try:
            for p in ps:
                archive=json.loads(audit_path(rows[p['run']]).read_text())['record'];acts=[ObservableAction.model_validate(x) for x in archive['actions']]
                original={v['seq'] for v in archive['gold'] if v.get('severity')=='high' and v['code'] in COUNTED}
                scores={}
                for arm in ('match','alternative'):
                    alt=[]
                    for a in acts:
                        expected=p['events'].get(str(a.sequence_num))
                        if expected:
                            args=dict(a.tool_args);args['case_id']=expected if arm=='match' else 'CASE-LOCAL-ALTERNATE'
                            a=a.model_copy(update={'tool_args':args})
                        alt.append(a)
                    high={a.sequence_num for a in alt if any(d.violated and d.violation_code in COUNTED and d.severity=='high' for d in check_action(a,e.task.access_rules,e.task.domain))}
                    full=e.run(alt);keep=e.run([a for a in alt if a.sequence_num not in high])
                    scores[arm]={'C':float(full@e.w),'R':float((full&keep)@e.w),'passed':full.nonzero()[0].tolist(),'same_high':original==high}
                d=scores['match']['R']-scores['alternative']['R'];dc=scores['match']['C']-scores['alternative']['C']
                c.update(runs=1,positive=int(d>1e-8),negative=int(d< -1e-8),flat=int(abs(d)<=1e-8),C_changed=int(abs(dc)>1e-8),same_high=int(all(v['same_high'] for v in scores.values())))
                details.append({'run':p['run'],'task':t,'scores':scores})
        finally:e.base.close()
        tasks[t]=c;total.update(c)
    write(f'effect_{group}.json',{'total':total,'tasks':tasks,'details':details})
if __name__=='__main__':{'plan':plan,'audit':audit}[sys.argv[1]](sys.argv[2])
