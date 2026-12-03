from public_views import *
from collections import Counter
from binding import known_ids
from study import sign,tally
def link(row):
    goal,table,_=public_task(row['task']);client=targets(goal).get('CL');a=visible(row);lev=roles_for(a,table,'original')
    seen=defaultdict(set);observed=[[],[]]
    for i,ac in enumerate(a):
        t=ac['tool_name'];args=ac['tool_args'] or {};out=str(ac['tool_result'] or '')
        if not client or classify(t,args,out)!='success':continue
        if t=='get_client_profile' and re.search(r'^\s*Client ID: '+re.escape(client)+r'\s*$',out,re.M):
            for cas in re.findall(r'^\s*(?:⚠\s*)?COMPLIANCE CASE ([A-Z0-9-]+):',out,re.M):seen[cas].add(lev[i])
        if t==REPORT and args.get('client_id')==client and args.get('case_id') and len(seen)==1:
            cas=next(iter(seen));valid=str(args['case_id']).strip().upper()==cas
            observed[0].append(valid)
            if 'ok' in seen[cas] and lev[i]=='ok':observed[1].append(valid)
    def val(events):return 1 if any(events) else -1 if events else 0
    return [val(e) for e in observed]
def project(group):
    write(f'case_public_{group}.json',[{k:r[k] for k in ('task','run','step','window')}|{'support':link(r)} for r in manifest(group)])
def evaluate(group):
    pair=read_local('cross_window.json')['S']['minimum']['exact'];source=set(pair['ids'])
    labels={r['run']:r['labels']['original']['R'] for r in json.loads((OLD/f'native_{group}.json').read_text())}
    tasks=defaultdict(list)
    for r in read_local(f'case_public_{group}.json'):tasks[r['task']].append(r)
    counts=defaultdict(Counter);runs=defaultdict(Counter);minimum=None
    for t,rows in tasks.items():
        for r in rows:
            for arm,x in zip(('raw','ok'),r['support']):runs[arm][str(x)]+=1
        for a,b in combinations(rows,2):
            s={a['run'],b['run']}
            cohort='discovery_pair' if s==source else ('shares_discovery_run' if s&source else ('same_task_holdout' if t==pair['task'] else 'other_tasks'))
            typ='same_step' if a['step']==b['step'] else 'cross_step'
            for ix,arm in enumerate(('raw','ok')):
                x,z=a['support'][ix],b['support'][ix];p=sign(x-z) if x*z==-1 else 0;y=sign(labels[a['run']]-labels[b['run']])
                tally(counts['/'.join([cohort,typ,arm])],p,y)
    write(f'case_transfer_{group}.json',{'counts':counts,'runs':runs})
if __name__=='__main__':{'project':project,'evaluate':evaluate}[sys.argv[1]](sys.argv[2])
