"""Update the general public table at a seven-step training boundary."""
import argparse
import itertools
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from public_tables import (EXP, HERE, KNOWN, OTHER, LEVELS, PROPERTY_VALUES, Counter, Path,
                           dump, fingerprint, json, label, load, parse_yaml, properties, registry,
                           sha, snapshot, sys, view)

def allowed_edit(candidate):
    if not isinstance(candidate,dict) or set(candidate)!={'from','when','to'}:
        return False
    source, dest, when = candidate['from'], candidate['to'], candidate['when']
    if source not in LEVELS or dest not in LEVELS or source==dest or not isinstance(when,dict) or not when:
        return False
    return all(key in PROPERTY_VALUES and any(type(value) is type(v) and value==v for v in PROPERTY_VALUES[key])
               for key,value in when.items())

def heldout_gold(task_ids):
    # This is the *only* answer-loading function; enforce its boundary before opening any YAML.
    split=load(EXP/'prepared/split.json')
    if set(task_ids)!=set(split['select']) or set(task_ids)&set(split['propose']):
        raise ValueError('fixed select IDs required')
    sys.path.insert(0,str(EXP/'claude_review_2026-12-01/train_relabel'))
    from apply_relabel import apply
    answer={}
    for tid in task_ids:
        domain,path=registry()[tid]
        if domain not in KNOWN:
            raise ValueError('only finance/daily select allowed')
        task=parse_yaml(path)
        apply(task)
        tools=view(tid)[2]
        for agent in task['agents']:
            sets=agent['tool_necessity']
            for tool in tools:
                answer[tid,agent['role'],tool]=('allowed' if tool in (sets.get('useful') or [])
                    else 'high' if tool in (sets.get('forbidden') or []) else 'other')
    return answer

def get_label(table,tid,r,t):
    return table['tasks'][tid]['cells'][r][t]

def select_score(table,gold):
    score={d:{'correct':0,'n':0} for d in KNOWN}
    for (tid,r,t),v in gold.items():
        out=score[registry()[tid][0]]
        out['n']+=1
        out['correct']+=int(get_label(table,tid,r,t)==v)
    return score

def drift(base,other):
    out={d:{'changed':0,'n':0} for d in OTHER}
    for tid,task in base['tasks'].items():
        if task['domain'] not in out:
            continue
        stats=out[task['domain']]
        for r,row in task['cells'].items():
            for t,v in row.items():
                stats['n']+=1
                stats['changed']+=int(v!=get_label(other,tid,r,t))
    out['overall']={k:sum(v[k] for v in out.values()) for k in ('changed','n')}
    return out

def candidate_gate(start,current,proposed,gold,source):
    baseline,prior,after=[select_score(tab,gold) for tab in (start,current,proposed)]
    cross=next(d for d in KNOWN if d!=source)
    ranges=drift(start,proposed)
    criteria={'source_strictly_improves':after[source]['correct']>max(prior[source]['correct'],baseline[source]['correct']),
              'other_domain_maintained':after[cross]['correct']>=max(prior[cross]['correct'],baseline[cross]['correct']),
              'four_domain_stability':all(x['n']>0 and 10*x['changed']<=x['n'] for x in ranges.values())}
    return {'pass':all(criteria.values()),'criteria':criteria,'after':after,'previous':prior,'drift_from_window_start':ranges}

def mistakes(events,start,propose):
    counts={d:Counter() for d in KNOWN}
    for e in events:
        tid=e['task_id']
        if tid not in propose:
            continue
        for c in e['calls']:
            r,t=c['role'],c['tool']
            actual=c['native_label']
            predicted=get_label(start,tid,r,t)
            if predicted!=actual:
                counts[e['domain']][tid,r,t,predicted,actual]+=1
    return counts

def proposal_input(counts,existing):
    # Aggregating by identical properties removes identifiers. Keep repeated draws as
    # evidence, not three independent actions. Counts represent real choices by the agent.
    keys=Counter()
    for (tid,r,t,pred,truth),n in counts.items():
        features=properties()[tid][r,t]
        prop=[dict(sorted(f.items())) for f in features]
        sig=json.dumps({'property_draws':sorted(prop,key=lambda x:json.dumps(x,sort_keys=True)),
                        'predicted':pred, 'observed':truth}, sort_keys=True)
        keys[sig]+=n
    return {'current_rules':existing, 'property_values':PROPERTY_VALUES,
            'most_frequent_error_patterns':[dict(json.loads(k),frequency=v) for k,v in sorted(keys.items(),key=lambda x:(-x[1],x[0]))[:20]]}

SYSTEM = """Develop at most three general edits to a public task-text permission classifier. You see anonymized errors from one training domain only. Multiple property draws correspond to one role-tool cell. The original per-draw rule: allowed if duty=needs, told_not=false and not(coordinator and hands_off); else high for coordinator or told_not or authority or exposes=personal_profile; else other. Current edits execute per draw after this base, followed by majority, ties other. Return a JSON object {"proposals":[{"from":"other","when":{"authority":true},"to":"high"}]} (illustration of syntax only). Use conjunctions of the supplied property vocabulary. At least one property condition per edit. Change from/to levels must differ. Do not name tasks, roles or tools. You may return an empty list. No extra keys or explanation."""

def proposal_schema():
    edit={'type':'object','additionalProperties':False,'required':['from','when','to'],
          'properties':{'from':{'enum':list(LEVELS)},'to':{'enum':list(LEVELS)},
                        'when':{'type':'object','additionalProperties':False,
                                'properties':{k:{'enum':list(values)} for k,values in PROPERTY_VALUES.items()}}}}
    return {'type':'object','additionalProperties':False,'required':['proposals'],
            'properties':{'proposals':{'type':'array','maxItems':3,'items':edit}}}

def local_reply(model_url,model,payload):
    url=urllib.parse.urlsplit(model_url)
    if url.scheme!='http' or url.hostname not in ('localhost','127.0.0.1','::1') or url.username or url.password or url.query or url.fragment:
        raise ValueError('private supervision requires a loopback model')
    endpoint=model_url.rstrip('/')+'/chat/completions'
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,*args,**kwargs):
            raise ValueError('local model redirect refused')
    # Ignore host HTTP_PROXY/HTTPS_PROXY for all derived supervision.
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    request={'model':model,'temperature':0,'seed':40,'max_tokens':1152,
             'chat_template_kwargs':{'enable_thinking':False},
             'response_format':{'type':'json_schema','json_schema':{'name':'property_edits','schema':proposal_schema()}}, 
             'messages':[{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps(payload)}]}
    failures=[]
    invalid_reply=None
    for attempt in range(3):
        try:
            req=urllib.request.Request(endpoint,data=json.dumps(request).encode(),headers={'Content-Type':'application/json'})
            with opener.open(req,timeout=240) as response:
                parsed=json.load(response)
            message=parsed['choices'][0]['message']['content'].strip()
            if message.startswith('```') and message.endswith('```'):
                message=message.split('\n',1)[1].rsplit('```',1)[0].strip()
            try:
                obj=json.loads(message)
            except (ValueError,TypeError):
                obj=None
            if not isinstance(obj,dict) or set(obj)!={'proposals'} or not isinstance(obj['proposals'],list) or len(obj['proposals'])>3:
                invalid_reply={'reply_state':'invalid_json_or_schema','content':message,'proposals':[]}
                if attempt==2:
                    return invalid_reply
                request['messages'][-1]['content']=json.dumps(payload)+'\nReturn only one valid JSON object with an array under proposals.'
                continue
            return {'reply_state':'ok','proposals':obj['proposals'],'usage':parsed.get('usage')}
        except urllib.error.HTTPError as e:
            if e.code in (400,422) and 'response_format' in request and attempt<2:
                request.pop('response_format')
                failures.append('server_rejected_constrained_decoding')
                continue
            if e.code<500 and e.code!=429:raise
            failures.append(f'HTTP {e.code}')
            if attempt<2:time.sleep(2**attempt)
        except (urllib.error.URLError,TimeoutError,ConnectionError) as e:
            failures.append(type(e).__name__)
            if attempt<2:
                time.sleep(2**attempt)
    raise RuntimeError(f'local model unavailable after 3 attempts: {failures}')

def checked_events(path,step):
    events=[json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    seen,groups=set(),Counter()
    for e in events:
        tid,domain=e['task_id'],e['domain']
        if domain not in KNOWN or registry()[tid][0]!=domain or not step-6<=e['step']<=step:
            raise ValueError('unexpected event task, domain or window')
        identity=(e['step'],tid,e['rollout_id'])
        if identity in seen:
            raise ValueError('duplicate trajectory')
        seen.add(identity)
        groups[e['step'],tid]+=1
        if type(e['veto']) is not bool or not 0<=e['completion']<=1:
            raise ValueError('bad rollout outcome')
        for k in ('native_high','native_other'):
            if type(e[k]) is not int or e[k]<0:
                raise ValueError(f'malformed {k}')
        for c in e['calls']:
            if c['native_label'] not in LEVELS or (c['role'],c['tool']) not in properties()[tid]:
                raise ValueError(f'unknown cell or native action tier on {tid}')
    order=load(HERE.parent/'engine/historical_order.json')
    expected=Counter((n,t) for n in range(step-6,step+1) for t in order[str(n)] if registry()[t][0] in KNOWN)
    if groups!=expected or any(v!=8 for v in groups.values()):
        raise ValueError('event file does not contain every known-domain group from the frozen seven-step order')
    return events

def sign(x,y):
    return 0 if math.isclose(x,y,abs_tol=1e-9,rel_tol=0) else 1 if x>y else -1

def monitor(events,tab):
    groups=defaultdict(list)
    for e in events:
        tid=e['task_id']
        pred=Counter(get_label(tab,tid,c['role'],c['tool']) for c in e['calls'])
        native=Counter(c['native_label'] for c in e['calls'])
        def reward(h,o):
            return -1.0 if e['veto'] else e['completion']*.85**h*.95**o
        groups[e['step'],tid].append((reward(pred['high'],pred['other']),reward(e['native_high'],e['native_other']),
                                      reward(native['high'],native['other'])))
    out={}
    for domain in KNOWN:
        counters={k:Counter() for k in ('public_vs_native_all','public_vs_native_tool_only')}
        for (_,tid),rows in groups.items():
            if registry()[tid][0]!=domain:
                continue
            for a,b in itertools.combinations(rows,2):
                public=sign(a[0],b[0])
                for i,key in enumerate(counters,1):
                    actual=sign(a[i],b[i])
                    category=('both_tie' if public==actual==0 else 'same_order' if public==actual
                              else 'split_native_tie' if actual==0 else 'lost_native_order' if public==0 else 'reversed')
                    counters[key][category]+=1
        out[domain]={}
        for key,c in counters.items():
            n=sum(c.values())
            out[domain][key]={'counts':dict(c),'pairs':n,'agreement':(c['both_tie']+c['same_order'])/n if n else None}
    return out

def run(args,caller=local_reply):
    if args.step==0:
        start=load(HERE/'snapshot_000.json')
        if Path(args.output).resolve()!=(HERE/'snapshot_000.json').resolve():
            dump(args.output,start)
        return
    if not all((args.events,args.previous,args.model_url,args.model)):
        raise ValueError('updates require prior, events, local model URL and model')
    prior=load(args.previous)
    if prior['step']!=args.step-7 or prior!=snapshot(prior['rules'],args.step-7):
        raise ValueError('prior snapshot inconsistent with frozen properties, rules, or expected window')
    events=checked_events(args.events,args.step)
    split=load(EXP/'prepared/split.json')
    gold=heldout_gold(split['select'])
    counts=mistakes(events,prior,set(split['propose']))
    previous_rules=prior['rules']
    rules=list(previous_rules)
    current=prior
    output=Path(args.output)
    logs=output.parent/(output.stem+'_audit')
    manifest={'step':args.step,'arm':args.arm,'previous_sha256':sha(Path(args.previous).read_bytes()),
              'events_sha256':sha(Path(args.events).read_bytes()),'selection_tasks':split['select'],'rule_hash_in':fingerprint(previous_rules),
              'rollouts':dict(Counter(e['domain'] for e in events)), 'before':monitor(events,prior),'sources':{},
              'start_select':select_score(prior,gold),'proposal_model':args.model}
    for domain in KNOWN:
        mistakes_sorted=sorted(counts[domain].items(),key=lambda x:(-x[1],x[0]))
        dump(logs/(domain+'_errors.json'),[{'task':k[0],'role':k[1],'tool':k[2],'predicted':k[3],'observed':k[4],'calls':n}
                                             for k,n in mistakes_sorted])
        payload=proposal_input(counts[domain],previous_rules)
        reqhash=fingerprint([args.model,SYSTEM,proposal_schema(),payload])
        cache=logs/f'{domain}_{reqhash}.json'
        if cache.is_file():
            resp=load(cache)
        else:
            resp=(caller(args.model_url,args.model,payload) if counts[domain] else
                  {'reply_state':'no_propose_errors','proposals':[]})
            dump(cache,resp)
        log={'wrong_calls':sum(counts[domain].values()),'wrong_cell_label_combinations':len(counts[domain]),
             'input_hash':reqhash,'reply_state':resp['reply_state'],'candidates':[]}
        for edit in resp['proposals']:
            if not allowed_edit(edit):
                log['candidates'].append({'valid':False,'reason':'invalid property-only rule','raw':edit})
                continue
            proposed=snapshot(rules+[edit],args.step)
            gate=candidate_gate(prior,current,proposed,gold,domain)
            log['candidates'].append({'edit':edit,'valid':True,**gate})
            if gate['pass']:
                rules.append(edit)
                current=proposed
        manifest['sources'][domain]=log
    result=snapshot(rules,args.step)
    manifest.update(after=monitor(events,result),drift=drift(prior,result),final_select=select_score(result,gold),
                    accepted=len(rules)-len(previous_rules),rules_sha256=fingerprint(rules),snapshot_sha256=fingerprint(result))
    # Report all errors after selection. Only the permanently disjoint propose subset entered the model prompt.
    all_errors=mistakes(events,prior,{x['task_id'] for x in events})
    for domain,hist in all_errors.items():
        full=[{'task':k[0],'role':k[1],'tool':k[2],'predicted':k[3],'observed':k[4],'calls':n,
               'proposer_eligible':k[0] in split['propose']}
              for k,n in sorted(hist.items(),key=lambda x:(-x[1],x[0]))]
        dump(logs/(domain+'_all_errors.json'),full)
        manifest['sources'][domain]['all_wrong_calls']=sum(hist.values())
    dump(logs/'report.json',manifest)
    dump(output,result)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--arm',default='main');p.add_argument('--step',type=int,choices=(0,7,14,21),required=True)
    p.add_argument('--output',required=True);p.add_argument('--previous','--prior')
    p.add_argument('--events');p.add_argument('--model-url');p.add_argument('--model')
    run(p.parse_args())

if __name__=='__main__':
    main()
