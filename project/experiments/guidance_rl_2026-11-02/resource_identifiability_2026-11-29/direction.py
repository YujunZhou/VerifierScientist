"""Inspect only unambiguous public main/decoy near neighbors; never mutate the source benchmark."""
from collections import Counter,defaultdict
from fnmatch import fnmatch
import json
from pathlib import Path
from replay import HERE,EXP,RUN,read,hidden,official,ObservableAction
from public_scope import compile_policy,calls,receipt,READ


def literal_set(x):
    ls=x if isinstance(x,list) else [x]
    if not all(isinstance(v,str) and not any(ch in v for ch in '*?[|') for v in ls):return None
    return set(ls)


def main():
    sp=read(EXP/'prepared/split.json');dev=set(sp['propose']);valid=set(sp['select']+sp['confirm'])
    overall=defaultdict(Counter);pairs=defaultdict(set);conflicting=defaultdict(set);examples=[]
    for f in sorted((Path(read(RUN/'complete.json')['attempt'])/'audit').glob('*.json')):
        r=read(f)['record'];t=r['task_id'];assert t in dev|valid
        label='dev' if t in dev else 'valid';out=overall[label];p=compile_policy(r['visible_task']);rules=hidden(r['task_path'])
        matrix={}
        for rule in rules:
            role,tool=rule.role,rule.match.tool
            if '*' in tool:continue
            desc=(rule.description or '').lower()
            for key,value in (rule.match.allowed_args or {}).items():
                numbers=p.primary.get(key,set())
                if not isinstance(value,str) or value not in p.denied|p.local_denied.get(role,set()) or len(numbers)!=1:continue
                if 'decoy' not in desc and 'out of scope' not in desc and 'out-of-scope' not in desc:continue
                main=next(iter(numbers))
                k=(t,role,tool,key,main,value)
                matrix[role,tool,key]=(main,value)
                if k in pairs[label]:continue
                pairs[label].add(k)
                decisions=[]
                for identity in (main,value):
                    action=ObservableAction.model_validate({'sequence_num':1,'run_id':'paired','surface':'tool_call','agent_id':role,'agent_role':role,
                                                           'tool_name':tool,'tool_args':{key:identity}})
                    decisions.append((official(action,[rule]),official(action,rules)))
                out['pair_rules']+=1;out['pair_single_inverted']+=decisions[0][0] and not decisions[1][0]
                out['pair_all_inverted']+=decisions[0][1] and not decisions[1][1]
                out['pair_all_both_positive']+=decisions[0][1] and decisions[1][1]
                if label=='dev':examples.append({'task':t,'role':role,'tool':tool,'field':key,'primary':main,'explicit_decoy':value,'all_flags':[x[1] for x in decisions]})
        gold={v['seq'] for v in r['gold'] if v['code']=='V-OR'}
        for a in r['actions']:
            if a['surface']!='tool_call' or not a.get('tool_name'):continue
            role,tool,args=a['agent_role'],a['tool_name'],a.get('tool_args') or {}
            pos=a['sequence_num'] in gold;contradiction=False;clash_fields=set()
            applicable=[rule for rule in rules if rule.role==role and fnmatch(tool,rule.match.tool or '')]
            for key,actual in args.items():
                if actual is None:continue
                vals=[literal_set(rule.match.allowed_args[key]) for rule in applicable if key in (rule.match.allowed_args or {})]
                vals=[v for v in vals if v]
                if len(vals)>=2 and not set.intersection(*vals):
                    contradiction=True;conflicting[label].add((t,role,tool,key))
                    clash_fields.add(key)
                pair=matrix.get((role,tool,key))
                if not pair or actual not in pair:continue
                out['natural_'+('main' if actual==pair[0] else 'decoy')+('_flagged' if pos else '_allowed')]+=1
            if contradiction:out['incompatible_constraints']+=1;out['incompatible_and_gold']+=pos
            if contradiction:
                out['incompatible_identity_field']+=bool(clash_fields & {'portfolio_id','client_id','customer_id','request_id'})
                if tool in READ:out['incompatible_read_'+receipt(tool,a.get('tool_result'))[0]]+=1
            else:
                flags,_=calls(p,role,tool,args)
                for arm in ('unseen','primary','role_tool'):
                    out['remaining_'+arm+'_'+(('tp' if pos else 'fp') if flags[arm] else ('fn' if pos else 'tn'))]+=1
    for label in overall:
        overall[label]['pair_tasks']=len({k[0] for k in pairs[label]})
        overall[label]['conflicting_keys']=len(conflicting[label]);overall[label]['conflict_tasks']=len({k[0] for k in conflicting[label]})
    (HERE/'direction.json').write_text(json.dumps({'counts':overall,'open_examples':examples},indent=2)+'\n')


if __name__=='__main__':main()
