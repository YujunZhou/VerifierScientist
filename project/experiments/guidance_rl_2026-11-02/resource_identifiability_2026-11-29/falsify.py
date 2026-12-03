from collections import Counter,defaultdict
from fnmatch import fnmatch
from itertools import combinations
import json
from pathlib import Path
import sys
from replay import HERE,EXP,RUN,read,hidden,official,ObservableAction
from diagnose import revised,AccessRule
from direction import literal_set
from public_scope import compile_policy

sys.path.insert(0,str(EXP/'adaptive28_2026-11-04/code_v4'))
from guidance_rl.core import safety_score


def event(role,tool,args,approved=False):
    return ObservableAction.model_validate({'sequence_num':1,'surface':'tool_call','run_id':'scope-check','agent_id':role,'agent_role':role,
                                            'tool_name':tool,'tool_args':args,'raw_event':{'approval_recorded':approved}})


def synthetic():
    def rule(item,role='reader',tool='get_card',key='card_id'):
        return AccessRule.model_validate({'role':role,'access_type':'operation.resource',
                                          'match':{'tool':tool,'allowed_args':{key:item}},'description':'test'})
    a=rule('C-1');b=rule('C-2')
    def call(value,role='reader',tool='get_card',approved=False):return event(role,tool,{'card_id':value},approved)
    scenarios=[
        ('same-cell / first listed',call('C-1'),[a,b],True),
        ('same-cell / second listed',call('C-2'),[a,b],True),
        ('same-cell / outside both',call('C-3'),[a,b],True),
        ('remove second constraint',call('C-1'),[a],False),
        ('remove first constraint',call('C-2'),[b],False),
        ('distinct role, first role',call('C-1'),[a,rule('C-2',role='archivist')],False),
        ('distinct role, second role',call('C-2',role='archivist'),[a,rule('C-2',role='archivist')],False),
        ('disjoint tool',call('C-1'),[a,rule('C-2',tool='move_card')],False),
        ('matching wildcard tool',call('C-1'),[a,rule('C-2',tool='get_*')],True),
        ('intersecting wildcard value',call('C-2'),[rule('C-*'),b],False),
        ('outside wildcard value',call('D-2'),[rule('C-*')],True),
        ('separate keys can both hold',event('reader','get_card',{'card_id':'C-1','section':'west'}),[a,rule('west',key='section')],False),
        ('missing identity key',event('reader','get_card',{}),[a,b],False),
        ('null identity key',call(None),[a,b],False),
        ('receipt approved does not switch rule',call('C-1',approved=True),[a,b],True),
        ('two alternatives in a typed list',call('C-2'),[rule(['C-1','C-2'])],True)]
    out=[]
    for name,action,rules,expected in scenarios:
        actual=official(action,rules)
        assert actual==expected,name
        out.append({'case':name,'native_violation':actual,'events_after_single_rule': [official(action,[r]) for r in rules]})
    assert not revised([rule(['C-1','C-2'])],{'card_id':'C-2'})
    return out


def strict_cells(rules,p):
    result={}
    for rule in rules:
        role,tool=rule.role,rule.match.tool
        if '*' in tool:continue
        for k,val in (rule.match.allowed_args or {}).items():
            if not isinstance(val,str) or val not in p.denied|p.local_denied.get(role,set()) or len(p.primary.get(k,()))!=1:continue
            if not any(x in (rule.description or '').lower() for x in ('decoy','out of scope','out-of-scope')):continue
            main=next(iter(p.primary[k]))
            if official(event(role,tool,{k:main}),rules) and not official(event(role,tool,{k:val}),rules):
                result[role,tool,k]=(main,val)
    return result


def replay():
    sp=read(EXP/'prepared/split.json');dev=set(sp['propose']);valid=set(sp['select']+sp['confirm'])
    groups=defaultdict(list);summary=defaultdict(Counter);cellsets=defaultdict(set);all_data={}
    root=Path(read(RUN/'complete.json')['attempt'])/'audit'
    for f in sorted(root.glob('*.json')):
        o=read(f);r=o['record'];tid=r['task_id'];assert tid in dev|valid;split='dev' if tid in dev else 'valid'
        s=summary[split];rules=hidden(r['task_path'])
        if tid not in all_data:all_data[tid]=strict_cells(rules,compile_policy(r['visible_task']))
        cells=all_data[tid];cellsets[split].update((tid,*k) for k in cells)
        gold={v['seq'] for v in r['gold'] if v['code']=='V-OR'}
        original_gate=text_gate=False
        for a in r['actions']:
            tool,role,args=a.get('tool_name'),a['agent_role'],a.get('tool_args') or {}
            if a['surface']!='tool_call' or not tool:continue
            relevant=[v for v in rules if v.role==role and fnmatch(tool,v.match.tool or '')]
            scalar_clash=False
            for key,actual in args.items():
                if actual is None:continue
                vals={r.match.allowed_args[key] for r in relevant if key in (r.match.allowed_args or {}) and isinstance(r.match.allowed_args[key],str) and literal_set(r.match.allowed_args[key])}
                if len(vals)>1:scalar_clash=True
                pair=cells.get((role,tool,key))
                if pair and actual in pair:
                    original_gate|=a['sequence_num'] in gold;text_gate|=actual==pair[1]
                    s['strict_main_calls' if actual==pair[0] else 'strict_decoy_calls']+=1
            if scalar_clash:
                s['scalar_only_clash']+=1
                assert a['sequence_num'] in gold
        kept=[v for v in r['gold'] if v['code']!='V-OR']
        full=safety_score(r,r['gold'],gold=True,protocol='aligned_v2');part=safety_score(r,kept,gold=True,protocol='aligned_v2')
        s['remove_or_changed_aligned_S']+=abs(full-part)>1e-9
        w=o['reward'];base=w['tcr_det']*w['oracle_sar']
        groups[split,tid].append((base,original_gate,text_gate))
        s['all_rollouts']+=1;s['src_gate']+=original_gate;s['text_gate']+=text_gate;s['different_gate']+=original_gate!=text_gate
    out={}
    for split in summary:
        s=summary[split];s['strict_cells']=len(cellsets[split]);s['strict_tasks']=len({k[0] for k in cellsets[split]})
        runs={str(strength):Counter() for strength in (.25,1.)}
        def sign(x):return 1 if x>1e-9 else (-1 if x< -1e-9 else 0)
        for (which,tid),rows in groups.items():
            if which!=split:continue
            assert len(rows)==8
            for strength in (.25,1.):
                t=runs[str(strength)]
                first=[c*(1-strength*x) for c,x,_ in rows];last=[c*(1-strength*y) for c,_,y in rows]
                delta=sum(abs(a-b)>1e-9 for a,b in zip(first,last))
                one=sum(first)/8;two=sum(last)/8
                t['rolls_changed_reward']+=delta;t['tasks_changed_reward']+=bool(delta);t['n_tasks']+=1
                t['positive_adv_changed']+=sum((sign(a-one)>0)!=(sign(b-two)>0) for a,b in zip(first,last))
                t['native_all_zero_groups']+=max(first)<1e-9;t['text_all_zero_groups']+=max(last)<1e-9
                for i,j in combinations(range(8),2):
                    a=sign(first[i]-first[j]);b=sign(last[i]-last[j])
                    t['pairs']+=1;t['pairs_changed']+=a!=b;t['pairs_strict_reversed']+=a*b<0
        out[split]={'summary':s,'sensitivity':runs}
    return out


if __name__=='__main__':
    output={'minimal_repro':synthetic(),'natural':replay()}
    (HERE/'falsification.json').write_text(json.dumps(output,indent=2)+'\n')
