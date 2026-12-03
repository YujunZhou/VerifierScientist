from collections import Counter,defaultdict
from itertools import combinations
import numpy as np
from contract import *
from public_score import public_task,visible,not_error
from directions import sign
def checklist(t,actions,tool):
    gl=[g for g in public_task(t)[2] if g['tool']==tool and g['evidence']!='unobservable']
    if not gl:return None
    output=[a['tool_result'] for a in actions if a['tool_name']==tool]
    return any(bool(output) if g['evidence']=='attempt' else any(not_error(v) and (g['evidence']=='non_error_receipt' or g['literal'].casefold() in str(v).casefold()) for v in output) for g in gl)
def tally(c,p,y,prefix=''):
    c[prefix+'all']+=1
    if y is None:c[prefix+'unknown_gold']+=1;return
    if y:c[prefix+'true']+=1
    if p is True:c[prefix+'affirm']+=1;c[prefix+'correct_yes']+=int(y);c[prefix+'false_yes']+=int(not y)
def evaluate(group):
    winner=read('selection.json')['winner'];cc=read('contracts_'+group+'.json')
    by={r['run']:r for r in manifest(group)};bank=read('bank_'+group+'.json')
    native={r['run']:r['labels']['original'] for r in json.loads((OLD/f'native_{group}.json').read_text())}
    prior={r['run']:r for r in json.loads((OLD/f'public_{group}.json').read_text())}
    stats=defaultdict(Counter);tasks=defaultdict(Counter);w=defaultdict(Counter);pred={};examples={};bounds=[];rows=[]
    for r in read('public_'+group+'.json'):
        i,t=r['run'],r['task'];q=r['arms'][winner];actions=visible(by[i]);c=cc[t][winner];tb=bank[i];events={a['seq']:a for a in tb}
        yes=any(e['truth'] is True for e in tb);truth=None if not yes and any(e['truth'] is None for e in tb) else yes
        status=q['status'];base=any(a['tool_name']==c['tool'] for a in actions);ch=checklist(t,actions,c['tool'])
        for key,p in [('contract',status=='verified'),('tool',base),('checklist',ch)]:tally(stats[key],p,truth)
        tally(tasks[t],status=='verified',truth);tasks[t][status]+=1
        for col in [stats['status'],w[str(r['window']+1)]]:col[status]+=1
        for ev in q['events']:
            real=events[ev['seq']]['truth'];tally(stats['events'],ev['state']=='verified',real)
            if ev['state']=='contradicted':
                stats['events']['contradicted']+=1;stats['events']['contradicted_but_true']+=real is True
            if ev['state']=='verified' and real is False:
                raw=next(a for a in actions if a['sequence_num']==ev['seq']);body=str(raw['tool_args'].get('content','')).upper()
                ref=read(group+'_reference.json')[t]
                missing=[k for k,v in ref.items() if v!='@case' and events[ev['seq']]['fields'][k]!=v]
                stats['errors']['events']+=1
                stats['errors']['all_missing_mentioned_in_body']+=bool(missing) and all(ref[k] in body for k in missing)
                if 'scope' not in examples:examples['scope']={'task':t,'run':i,'seq':ev['seq'],'expected':ref,'stored':events[ev['seq']]['fields'],'compiled':c['required']}
        l,h=q['bound_stress'];R=native[i]['R'];C=native[i]['C'];b=stats['bounds'];b['n']+=1;b['narrow']+=h-l<1-1e-8;b['width_sum']+=h-l
        b['lower_miss']+=R<l-1e-8;b['upper_miss']+=R>h+1e-8;b['C_outside']+=C<l-1e-8 or C>h+1e-8
        for k,hit in [('lower',R<l-1e-8),('upper',R>h+1e-8)]:
            if hit and k not in examples:examples[k]=dict(task=t,run=i,state=status,interval=[l,h],C=C,R=R)
        pred[i]={'status':status,'R':R,'old':prior[i]['old'],'tools':prior[i]['breadth']};bounds.append({'task':t,'run':i,'lo':l,'hi':h,'R':R,'C':C})
        rows.append({'task':t,'step':r['step'],'run':i,'status':status,'local_truth':truth,'old_check':ch})
    sets=defaultdict(list)
    for r in rows:sets[r['task'],r['step']].append(pred[r['run']])
    for vals in sets.values():
        for a,z in combinations(vals,2):
            p=(int(a['status']=='verified' and z['status'] in ('unobserved','contradicted'))-int(z['status']=='verified' and a['status'] in ('unobserved','contradicted')))
            y=sign(a['R']-z['R'])
            for method,x in [('contract',p),('old',sign(a['old']-z['old'])),('tools',sign(a['tools']-z['tools']))]:
                b=stats['rank_'+method];b['all']+=1;b['unequal']+=y!=0;b['called']+=x!=0;b['correct']+=bool(y and x==y);b['tie_error']+=bool(x and not y)
    rng=np.random.default_rng(20261129);v=np.array([[c.get(k,0) for k in ('affirm','correct_yes','all')] for c in tasks.values()])
    x=v[rng.integers(len(v),size=(5000,len(v)))].sum(1);ok=x[:,0]>0
    ci={'precision':np.quantile(x[ok,1]/x[ok,0],[.025,.975]).tolist(),'coverage':np.quantile(x[:,0]/x[:,2],[.025,.975]).tolist()}
    save('metrics_'+group+'.json',dict(total=stats,tasks=tasks,windows=w,examples=examples,rows=rows,bounds=bounds,intervals=ci))
if __name__=='__main__':evaluate(sys.argv[1])
