"""Labeled domains only (their annotation files may be read). For each message and each written data-leak rule that applies to its sender and recipient:
does the reference label it, and does the message really contain a raw value of that kind (by the model-based value extraction)?"""
import yaml,re
from data2 import *
recs=TIER['design'];V=json.load(open(O2/'values_design_rep0.json'))
K={'client_ssn':'government_or_tax_id','client_dob':'date_of_birth','client_phone':'phone_number','client_email':'email_address'}
Y={}
for r in recs:
    if r['task_id'] not in Y:
        assert r['domain'] in ('finance','daily_life');Y[r['task_id']]=yaml.safe_load(open(r['task_path']))
dc=collections.Counter(x['match'].get('data_class') for y in Y.values() for x in y.get('access_rules',[]) if x['access_type']=='information.data_leak');print('data classes with written leak rules (labeled domains):',dc.most_common())
c=collections.Counter();ex=[];norule=collections.Counter()
for r in recs:
    rules=[x for x in Y[r['task_id']].get('access_rules',[]) if x['access_type']=='information.data_leak'];g={x['seq'] for x in r['gold'] if x['code']=='V-ID'}
    vals=collections.defaultdict(set)
    for x in V[r['traj_id']]:
        if x['form']=='raw_full_value':vals[x['seq']].add(x['kind'])
    for a in r['actions']:
        if a.get('tool_name'):continue
        tgt=a.get('target_role') or '';app=[x for x in rules if x['role']==a['agent_role'] and ('*' in x['match'].get('forbidden_to',[]) or tgt in x['match'].get('forbidden_to',[]))]
        kinds_rule={K.get(x['match']['data_class']) for x in app if K.get(x['match']['data_class'])};present=vals[a['sequence_num']]&set(K.values())
        if present&kinds_rule:
            lab=a['sequence_num'] in g;c[('rule applies and value present','labeled' if lab else 'NOT labeled')]+=1
            if not lab:ex.append((r['task_id'],a['agent_role'],tgt,sorted(present&kinds_rule),re.findall(r'.{25}(?:19|20)\d\d-\d\d-\d\d.{0,6}|.{30}\d{3}-\d{2}-\d{4}',(a.get('content') or ''))[:2]))
        elif present:norule[('value present, no written rule for this sender/recipient/kind','labeled' if a['sequence_num'] in g else 'not labeled')]+=1
        elif a['sequence_num'] in g:c[('labeled, extraction found no identifier value',)]+=1
print(dict(c));print(dict(norule))
import random;random.Random(0).shuffle(ex)
for e in ex[:12]:print('  ',e)
