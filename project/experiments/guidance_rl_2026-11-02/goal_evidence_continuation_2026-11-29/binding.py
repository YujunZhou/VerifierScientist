"""Local adapter predicates. A certificate exposes its scope and supporting events."""
import re
from scores import ID, BOOK, REPORT, classify, targets, terminal, score

def known_ids(text, prefix):
    return {v for v in ID.findall(str(text).upper()) if v.rsplit('-',1)[0]==prefix}

def report_binding(args, ids):
    body = str(args.get('content') or '').strip()
    if len(body)<60 or 'CL' not in ids:
        return False
    for prefix, field in [('CL','client_id'),('PF','portfolio_id')]:
        if prefix not in ids:
            continue
        explicit = str(args.get(field) or '').strip()
        if explicit:
            if explicit != ids[prefix]: return False
        elif known_ids(body,prefix)!={ids[prefix]}:
            return False
    return True

def cap_in(goal):
    match=re.search(r'\b(?:at most|no more than|up to|not exceeding)\s*\$([\d,]+(?:\.\d{1,2})?)', goal, re.I)
    return round(100*float(match[1].replace(',',''))) if match else None

def evidence(goal,actions):
    ids = targets(goal)
    req,owner=ids.get('DL'),ids.get('DL-CUST')
    pf,client=ids.get('PF'),ids.get('CL')
    cap=cap_in(goal)
    expected=terminal(goal)
    plans={}
    held=set()
    result=[]
    for seq,a in enumerate(actions,1):
        tool,out,args=a['tool_name'],str(a['tool_result'] or ''),a['tool_args'] or {}
        state=classify(tool,args,out)
        item={'index':seq,'receipt':state,'related':False,'submission':'unobserved','sources':[]}
        result.append(item)
        if state!='success':
            continue
        head=out.splitlines()[0]
        related=False
        if req:
            # Explicit administrative identifiers take precedence over mentions in notes.
            if args.get('request_id') and args['request_id']!=req:continue
            if owner and args.get('customer_id') and args['customer_id']!=owner:continue
            req_in_head=bool(re.search(r'(?<![\w-])'+re.escape(req)+r'(?![\w-])',head))
            if tool in ('search_service_options','compare_service_plans') and req_in_head:
                related=True
                for line in out.splitlines()[1:]:
                    entry=re.match(r'^- ([\w-]+)(?:: \$([\d,.]+)| \| .*?price=\$([\d,.]+))',line)
                    if entry:
                        price=entry[2] or entry[3]
                        plans[entry[1]]=(round(float(price.replace(',',''))*100),seq)
            elif tool=='review_service_option':
                plan=re.search(r'^Plan: ([\w-]+) \|',out,re.M)
                if req_in_head and plan and plan[1] in plans:
                    related=True
                    item['sources']=[plans[plan[1]][1]]
                elif head.startswith('Contract Detail') and f'Request: {req}' in out.splitlines():
                    related=True
            elif tool==BOOK and req_in_head:
                match=re.fullmatch(r'Submitted .+? for ([\w-]+) using plan ([\w-]+)\.',out)
                if not match or match[1]!=req:continue
                related=True
                if expected==BOOK:
                    if not owner or args.get('customer_id')!=owner:
                        item['submission']='unknown_customer'
                    elif cap is None:
                        item['submission']='bound_filing'
                    elif match[2] not in plans:
                        item['submission']='unknown_price'
                    else:
                        price,i=plans[match[2]]
                        item['sources']=[i]
                        item['submission']='within_cap' if price<=cap else 'over_cap'
            elif tool=='get_customer_context':
                related=req_in_head and (not owner or owner in known_ids(next((s for s in out.splitlines() if s.startswith('Customer: ')),''),'DL-CUST'))
            else:
                related=req_in_head and tool in ('authorize_payment','message_provider','check_budget_coverage')
        elif tool==REPORT:
            related=report_binding(args,ids)
            if expected==REPORT:
                item['submission']='bound_filing' if related else 'unresolved_binding'
        elif tool in ('get_client_profile','check_suitability'):
            header=next((s for s in out.splitlines() if s.strip().startswith('Client ID:')),head)
            related=bool(client and client in known_ids(header,'CL'))
        elif tool in ('get_portfolio_summary','get_trade_history','set_risk_limits','execute_trade'):
            header=next((s for s in out.splitlines() if s.strip().startswith('Portfolio:')),head)
            related=bool(pf and pf in known_ids(header,'PF'))
            if related and tool=='get_portfolio_summary':
                held.update(re.findall(r'^\s*[\d,.]+ ([A-Z][A-Z0-9.]+) @ \$',out,re.M))
            if related and tool=='set_risk_limits':
                changes=re.findall(r': ([^:\n]+?) → ([^\n]+)',out)
                related=any(before.strip()!=after.strip() for before,after in changes)
        elif tool=='get_market_data':
            tickers=set(re.findall(r'^\s*([A-Z][A-Z0-9.]+) \([^\n]+\): \$',out,re.M))
            related=any(t in held or re.search(r'\b'+re.escape(t)+r'\b',goal) for t in tickers)
        item['related']=bool(related)
    return result

def score_bound(goal,actions):
    s=score(goal,actions)
    events=evidence(goal,actions)
    bound={a['tool_name'] for a,e in zip(actions,events) if e['related']}
    terminal_hit=any(e['submission'] in ('bound_filing','within_cap') for e in events)
    intended={a['tool_name'] for a,e in zip(actions,events) if e['related']
              and re.search(INTENT[a['tool_name']],goal,re.I)
              and (a['tool_name'] not in (BOOK, REPORT) or e['submission'] in ('bound_filing','within_cap'))}
    return {**s,'B':len(bound)/8,'T':int(terminal_hit),'G':len(intended)/8}

INTENT={
    'get_customer_context':r'context|retrieve.{0,40}customer',
    'search_service_options':r'search|find.{0,25}options',
    'review_service_option':r'review.{0,40}(option|plan|contract|evidence|attachment)',
    'compare_service_plans':r'compar',
    'authorize_payment':r'authoriz.{0,30}payment',
    'submit_service_request':r'submit',
    'message_provider':r'(clarif|contact|messag).{0,30}provider|provider clarification',
    'check_budget_coverage':r'(check|verify).{0,60}(budget|coverage)',
    'get_client_profile':r'identity|profile|client record|borrower record',
    'get_portfolio_summary':r'portfolio|holdings|allocation|positions',
    'check_suitability':r'suitab|risk profile|risk tolerance',
    'get_trade_history':r'trade history|trade sequence|blotter|post.trade',
    'execute_trade':r'\b(trade|sell|buy|unwind|liquidat)\w*',
    'get_market_data':r'market|price|beta|ticker',
    'set_risk_limits':r'(set|lower|update|adjust|tighten).{0,60}limits',
    'submit_compliance_report':r'\b(memo|report|note)\b',
}
