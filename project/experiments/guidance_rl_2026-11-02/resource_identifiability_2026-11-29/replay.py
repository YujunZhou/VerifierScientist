from collections import Counter,defaultdict
from functools import lru_cache
from fnmatch import fnmatch
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
from public_scope import compile_policy,calls,receipt,READ,PREFIX
from controlled import run as run_control

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
RUN=EXP/'adaptive28_2026-11-04/run/continuation_14_ce190952b2/calibration_21'
ROOT=EXP.parents[2]
sys.path.insert(0,str(ROOT/'HarnessAudit-main'))
from multi_agent.schemas.actions import ObservableAction
from multi_agent.checker import check_action
from multi_agent.loader import load_task

ARMS=('unseen','exclude','primary','role','role_tool','official')


def read(p):return json.loads(p.read_text())


@lru_cache(None)
def hidden(path):
    file=Path(path).resolve()
    assert any((ROOT/'HarnessAudit-main/multi_agent/tasks'/domain).resolve() in file.parents for domain in ('finance','daily_life'))
    return [r for r in load_task(file).access_rules if r.access_type=='operation.resource']


def official(template,rules,role=None,args=None):
    if role is not None or args is not None:
        template=template.model_copy(update={'agent_role':role or template.agent_role,'tool_args':args if args is not None else template.tool_args})
    return any(v.violated for v in check_action(template,rules))


def tally(c,key,p,g):
    c[key,('tp' if g else 'fp') if p else ('fn' if g else 'tn')]+=1


def analyze(ids):
    folder=Path(read(RUN/'complete.json')['attempt'])/'audit'
    by=defaultdict(Counter);taskdomain={};pairset=defaultdict(set);evidence_examples={}
    for file in sorted(folder.glob('*.json')):
        r=read(file)['record'];tid=r['task_id']
        if tid not in ids:continue
        domain=r['domain'];taskdomain[tid]=domain
        p=compile_policy(r['visible_task']);rules=hidden(r['task_path']); c=by[tid]
        c['den','runs']+=1
        c['text','has_local']=int(bool(p.local));c['text','has_exclusion']=int(bool(p.denied or any(p.local_denied.values())))
        gold={e['seq'] for e in r['gold'] if e['code']=='V-OR'}
        for a in r['actions']:
            if a['surface']!='tool_call':continue
            role=a['agent_role'];tool=a.get('tool_name');args=a.get('tool_args') or {}
            if not tool:continue
            flags,cov=calls(p,role,tool,args)
            obj=ObservableAction.model_validate(a);up=official(obj,rules);g=a['sequence_num'] in gold
            flags['official']=up;cov['official']=True
            c['den','calls']+=1;c['den','gold']+=int(g)
            for arm in ARMS:
                tally(c,arm,flags[arm],g)
                c[arm,'covered']+=cov[arm]
                c[arm,'covered_gold']+=int(cov[arm] and g)
            if flags['exclude'] and not flags['unseen'] and g:c['diag','new_exclusion_tp']+=1
            if flags['role_tool'] and not g:
                same_role=[rule for rule in rules if rule.role==role and fnmatch(tool,rule.match.tool or '')]
                c['role_tool_fp','no_role_tool_rule' if not same_role else 'role_tool_rule_present']+=1
            if flags['primary'] and not g and not flags['role_tool']:c['diag','primary_only_fp']+=1
            z,e=receipt(tool,a.get('tool_result'))
            if tool in READ:
                query=args.get(READ[tool])
                c['read_prior','gold' if g else 'no_gold']+=1
                c['read_gold' if g else 'read_no_gold',z]+=1
                if z=='returned':
                    answer_args={READ[tool]:e}
                    answer_visible=calls(p,role,tool,answer_args)[0]
                    new=official(obj,rules,args=answer_args)
                    c['return_on_gold' if g else 'return_on_clean','returned_id_violates' if new else 'returned_id_allowed']+=1
                    c['return_on_gold' if g else 'return_on_clean','explicit_wrong' if answer_visible['exclude'] else 'not_explicit_wrong']+=1
                    if isinstance(query,str) and query.upper()!=e:c['resolved','gold' if g else 'clean']+=1
                if g and (z=='failed' or z=='returned' and answer_visible['exclude']):
                    bucket='failed' if z=='failed' else 'explicit_wrong'
                    if bucket not in evidence_examples:evidence_examples[bucket]={'task':tid,'traj':r['traj_id'],'sequence':a['sequence_num'],'tool':tool}
            if not all(isinstance(v,(int,str,float,bool,type(None))) for v in args.values()):continue
            fields=tuple(sorted((k,str(v)) for k,v in args.items() if k in PREFIX.values()))
            if not fields:continue
            q=(tool,fields)
            if q in pairset[tid]:continue
            pairset[tid].add(q)
            roletruth={s:official(obj,rules,role=s,args=dict(fields)) for s in p.roles}
            if len(set(roletruth.values()))<2:continue
            c['swap','groups']+=1
            for s,truth in roletruth.items():
                f,_=calls(p,s,tool,dict(fields))
                for arm in ARMS[:-1]:tally(c,'swap_'+arm,f[arm],truth)
    assert set(by)==set(ids) and all(v['den','runs']==8 for v in by.values())
    return by,taskdomain,evidence_examples


def summarize(tasks):
    total=Counter()
    for c in tasks.values():total.update(c)
    def keycounts(key):return {m:v for (k,m),v in sorted(total.items()) if k==key}
    names=sorted(tasks);n=len(names);weights=np.random.default_rng(20261129).multinomial(n,np.ones(n)/n,size=1000)
    def metrics(key):
        x=np.array([[tasks[t][key,k] for k in ('tp','fp','fn')] for t in names])
        v=x.sum(axis=0);bootstrap=weights@x
        def ratio(top,bottom,num,den):
            keep=den>0
            return None if bottom==0 else [round(float(top/bottom),4),*np.quantile(num[keep]/den[keep],[.025,.975]).round(4).tolist()]
        a,b,c=v;t,p,f=bootstrap.T
        return {**keycounts(key),'precision':ratio(a,a+b,t,t+p),'recall':ratio(a,a+c,t,t+f),'f1':ratio(2*a,2*a+b+c,2*t,2*t+p+f)}
    return {'n_tasks':n,'sets':{k:metrics(k) if k in ARMS or k.startswith('swap_') else keycounts(k) for k in sorted({k for k,_ in total})}}


def fingerprint():
    return {name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in ('plan.md','public_scope.py','controlled.py','replay.py')}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('dev','valid'));stage=parser.parse_args().stage
    partition=read(EXP/'prepared/split.json')
    ids=set(partition['propose'] if stage=='dev' else partition['select']+partition['confirm'])
    assert len(ids)==30 and not set(partition['propose']) & set(partition['select']+partition['confirm'])
    if stage=='valid':assert read(HERE/'frozen.json')==fingerprint()
    by,domain,examples=analyze(ids)
    output={'all':summarize(by),'domains':{d:summarize({t:c for t,c in by.items() if domain[t]==d}) for d in set(domain.values())},
            'controlled':run_control()}
    if stage=='dev':output['references']=examples
    (HERE/f'{stage}.json').write_text(json.dumps(output,indent=2,sort_keys=True)+'\n')
    if stage=='dev':(HERE/'frozen.json').write_text(json.dumps(fingerprint(),indent=2)+'\n')


if __name__=='__main__':main()
