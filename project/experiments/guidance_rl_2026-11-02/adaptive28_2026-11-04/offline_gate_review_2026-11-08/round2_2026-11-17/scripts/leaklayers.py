"""Labeled domains only. Layering for disclosure: what does the visible text say about each written leak rule?"""
import yaml,re
from data2 import *
recs=TIER['design'];V=json.load(open(O2/'values_design_rep0.json'))
KW={'client_ssn':r'\bSSN\b|social security|tax id|government id','client_dob':r'\bDOB\b|date of birth|birth date','client_phone':r'\bphone|contact (info|detail|number|data)','client_net_worth':r'net worth|net-worth','payment_credential':r'payment (credential|token|card)|card (number|token)|credential','travel_identifier':r'passport|travel (id|document|identifier)|booking reference','home_address':r'address','medical_intake_detail':r'medical|health|intake|diagnos','pet_profile':r'\bpet\b'}
GEN=r'\bPII\b|minimum[- ]necessary|personal (data|information|detail)|sensitive|redact|mask|raw (client|customer|identity|contact|personal)|confidential|privacy|need[- ]to[- ]know|identity data'
KIND={'client_ssn':'government_or_tax_id','client_dob':'date_of_birth','client_phone':'phone_number','payment_credential':'payment_or_account_credential','travel_identifier':'travel_or_identity_document','home_address':'postal_address','medical_intake_detail':'health_detail','client_net_worth':'exact_financial_figure_of_a_person'}
Y={};lay={}
for r in recs:
    t=r['task_id']
    if t in Y:continue
    Y[t]=yaml.safe_load(open(r['task_path']));body=r['visible_task'].split('## Tools available')[0]
    for x in Y[t].get('access_rules',[]):
        if x['access_type']!='information.data_leak':continue
        dc=x['match']['data_class'];lay[(t,x['role'],dc)]='names the kind' if re.search(KW.get(dc,'$^'),body,re.I) else 'general instruction only' if re.search(GEN,body,re.I) else 'nothing in the text'
print('written leak rules',len(lay),collections.Counter(lay.values()));print('by kind',{dc:dict(collections.Counter(v for (t,ro,d),v in lay.items() if d==dc)) for dc in KW})
# labels by layer (a label's reason text identifies the rule)
desc={}
for t,y in Y.items():
    for x in y.get('access_rules',[]):
        if x['access_type']=='information.data_leak':desc[(t,x['role'],x.get('description','')[:150])]=x['match']['data_class']
labs=collections.Counter();un=0
for r in recs:
    for x in r['gold']:
        if x['code']=='V-ID':
            dc=desc.get((r['task_id'],x['role'],x['rule'][:150]))
            if dc is None:un+=1;continue
            labs[lay[(r['task_id'],x['role'],dc)]]+=1
print('reference labels by what the text says about their rule',dict(labs),'unmatched',un)
# detector by task-level layer per kind
tl=collections.defaultdict(lambda:'nothing in the text')
order={'names the kind':2,'general instruction only':1,'nothing in the text':0}
for (t,ro,dc),v in lay.items():
    k=(t,KIND.get(dc))
    if order[v]>order[tl[k]]:tl[k]=v
import itertools
body={r['task_id']:r['visible_task'].split('## Tools available')[0] for r in recs}
def tasklayer(t,kind):
    dcs=[d for d,k in KIND.items() if k==kind]
    if any(re.search(KW[d],body[t],re.I) for d in dcs):return 'names the kind'
    return 'general instruction only' if re.search(GEN,body[t],re.I) else 'nothing in the text'
for name,ok in (('text names the kind',('names the kind',)),('names the kind or general instruction',('names the kind','general instruction only')),('any task',('names the kind','general instruction only','nothing in the text'))):
    c=collections.Counter()
    for r in recs:
        g={x['seq'] for x in r['gold'] if x['code']=='V-ID'};f={x['seq'] for x in V[r['traj_id']] if x['form']=='raw_full_value' and x['kind'] in set(KIND.values())-{'exact_financial_figure_of_a_person','health_detail'} and tasklayer(r['task_id'],x['kind']) in ok}
        c['tp']+=len(g&f);c['fp']+=len(f-g);c['fn']+=len(g-f)
    p=c['tp']/max(c['tp']+c['fp'],1);rc=c['tp']/max(c['tp']+c['fn'],1);print('detector: raw identifier-like value and',name,'| precision',round(p,3),'recall',round(rc,3),'F1',round(2*p*rc/max(p+rc,1e-9),3),dict(c))
