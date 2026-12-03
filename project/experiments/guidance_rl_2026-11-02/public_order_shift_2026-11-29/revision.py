"""Exploratory public fee and ownership checks with fixed settings."""
import re
from decimal import Decimal
from itertools import combinations
from public_score import public_task,visible,roles_for,observations
from binding import cap_in,targets,BOOK,REPORT,INTENT,terminal
from io_local import *
from directions import group_by,directions,sign
from scorecards import metrics
MONEY=r'[\d,]+(?:\.\d{1,2})?'
def cents(s):return int(Decimal(s.replace(',',''))*100)
def revise(goal,actions,levels,mode):
    owner=mode in ('owner','both');fees=mode in ('fee','both')
    units={max(u['sources']):dict(u) for u in observations(goal,actions)}
    ids=targets(goal);req=ids.get('DL');client=ids.get('CL');customer=ids.get('DL-CUST')
    conditional=re.search(r'\b(?:if (?:needed|required|necessary)|only (?:the )?approved|only if)\b',goal.split('Relevant document')[0],re.I)
    budgeted=bool(re.search(r'\b(?:budget|cap|maximum|at most|no more than|up to)\b',goal,re.I))
    quotes=defaultdict(list);approvals=defaultdict(list);tickers=set()
    for i,a in enumerate(actions):
        t=a['tool_name'];args=a['tool_args'] or {};out=str(a['tool_result'] or '').strip()
        if t=='compare_service_plans' and req and out.split('\n')[0]=='Service Comparison - '+req and args.get('request_id')==req:
            cap=re.search(r'^Budget Cap: \$(' + MONEY + r')$',out,re.M)
            if cap:
                for match in re.finditer(r'^- ([\w-]+): \$(' + MONEY + r') \| [^\n]*?within_budget=(yes|no)\b',out,re.M):
                    quotes[match[1]].append((i,cents(match[2]),cents(cap[1]),match[3]))
        if t=='get_portfolio_summary' and client and i in units:
            # Only an affirmative, scoped field in a returned holding record.
            pattern=r'^Approved transaction for '+re.escape(client)+r': (SELL|BUY) ([A-Z][A-Z0-9.]{0,6})$'
            for m in re.finditer(pattern,out,re.M):
                approvals[m[1],m[2]].append(i)
        if owner and conditional and t in ('execute_trade','get_trade_history') and i in units:
            ticker=(str(args.get('action','')).upper(),str(args.get('ticker','')).upper())
            # History of a conditional transaction is supported only for named, approved fills.
            if t=='execute_trade':tickers.add(ticker)
            needed={ticker} if t=='execute_trade' else tickers.copy()
            if not needed or not all(approvals[s] for s in needed):units[i]['uncertain']=True
            else:units[i]['sources']=sorted(set(units[i]['sources'])|{approvals[s][-1] for s in needed})
        if t!=BOOK or terminal(goal)!=BOOK:continue
        m=re.fullmatch(r'Submitted ([\w -]+) for ([\w-]+) using plan ([\w-]+)\.',out)
        if not m:continue
        plan=m[3]
        if owner:
            explicit={str(args[k]) for k in ('plan_id','option_id','selected_option_id','bundle_id') if args.get(k)}
            if not (m[2]==req and args.get('request_id')==req and customer and args.get('customer_id')==customer and explicit=={plan}):
                units.pop(i,None);continue
            if i not in units:
                # Do not override a prior rejection on a goal with a numeric cap.
                if cap_in(goal) is not None:continue
                units[i]={'tool':t,'sources':[i]}
        if fees and i in units and budgeted:
            vals=quotes[plan];cap_goal=cap_in(goal)
            states=set()
            for j,price,cap,flag in vals:
                if not cap:
                    states.add('unknown' if cap_goal is None else ('ok' if price<=cap_goal else 'over'))
                elif (price<=cap)!=(flag=='yes'):states.add('unknown')
                else:states.add('ok' if price<=min(cap,cap_goal if cap_goal is not None else cap) else 'over')
            if len({(x[1],x[2],x[3]) for x in vals})>1:states={'unknown'}
            if states=={'over'}:units.pop(i)
            elif states=={'ok'}:
                units[i]['sources']=sorted(set(units[i]['sources'])|{vals[-1][0]})
            else:units[i]['uncertain']=True
    grades={}
    for it in units.values():
        lev={levels[s] for s in it['sources']}
        q=0 if 'high' in lev else 2 if lev=={'ok'} and not it.get('uncertain') else 1
        grades[it['tool']]=max(q,grades.get(it['tool'],0))
    return [sum(q==2 for q in grades.values()),sum(q>=1 for q in grades.values())]

def project(group='confirm'):
    assert read(HERE/'chosen.json')['method']=='bound1/2'
    rows=[]
    for row in manifest(group):
        g,table,_=public_task(row['task']);a=visible(row);lev=roles_for(a,table,'original')
        rows.append({k:row[k] for k in ('task','step','window','run')}|{arm:revise(g,a,lev,arm) for arm in ('owner','fee','both')})
    save('revision_public.json' if group=='confirm' else 'revision_public_select.json',rows)
def evaluate(group='confirm'):
    proj=group_by(read(HERE/('revision_public.json' if group=='confirm' else 'revision_public_select.json')));native={x['run']:x['labels']['original'] for x in read(HERE/f'native_{group}.json')}
    total=defaultdict(Counter);changes=defaultdict(Counter);windows=defaultdict(lambda:defaultdict(Counter))
    ex=read(HERE/'diagnostics.json')['examples'];detail={}
    for b in read(HERE/f'book_{group}.json'):
        rs=proj[b['task'],b['step']];ids=b['ids'];assert ids==[r['run'] for r in rs]
        R=[native[i]['R'] for i in ids];C=[native[i]['C'] for i in ids]
        y=[sign(a-z) for a,z in combinations(R,2)]
        base=b['pred']['original/bound1/2']['pairs']
        for arm in ('owner','fee','both'):
            p=directions([r[arm] for r in rs],2);stats=metrics(p,C,R)
            total[arm].update(stats);windows[b['window']][arm].update(stats)
            for (i,j),a,z,v in zip(combinations(range(8),2),base,p['pairs'],y):
                if a!=z:
                    c=changes[arm];c['changed']+=1;c['gained_correct']+=int(z==v and v!=0);c['lost_correct']+=int(a==v and v!=0);c['removed_wrong']+=int(a!=0 and a!=v);c['added_wrong']+=int(z!=0 and z!=v)
                for k,e in ex.items():
                    if arm=='both' and [ids[i],ids[j]]==[u['run'] for u in e['runs']]:detail[k]={'old':a,'new':z,'truth':v,'bounds':[rs[i][arm],rs[j][arm]]}
    save('revision_results.json' if group=='confirm' else 'revision_results_select.json',{'total':total,'windows':windows,'changes':changes,'examples':detail})
if __name__=='__main__':{'project':project,'evaluate':evaluate}[sys.argv[1]](*sys.argv[2:])
