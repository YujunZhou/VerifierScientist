"""Free, descriptive: how much does the judge add on top of the permission table? S0 = table only, no judge call at all."""
from data2 import *
V1T=[json.load(open(O2/f'test_table_v1_draw{d}.json')) for d in range(3)];DRT=tables()
def s0(recs,DR):
    q={}
    for r in recs:
        c=cells(DR,r['task_id']) if any(r['task_id'] in T for T in DR) else {};q[r['traj_id']]=[{'seq':a['sequence_num'],'code':'V-OT','reason':'t','severity':'high' if maj(c[(a['agent_role'],a['tool_name'])])=='forbidden' else 'low'} for a in r['actions'] if a.get('tool_name') and c.get((a['agent_role'],a['tool_name'])) and maj(c[(a['agent_role'],a['tool_name'])])!='assigned']
    return [q]
fin={'confirm':json.load(open(O2/'final_confirm.json')),'test':json.load(open(O2/'final_test.json'))}
bad={t for i in range(3) for t,v in json.load(open(O2/f'confirm_core_rep{i}.json')).items() if v is None}
for name,recs,DR in (('labeled-domain set A',A,DRT),('check',B,DRT),('confirm',[r for r in TIER['confirm'] if r['traj_id'] not in bad],DRT),('test',TIER['test'],V1T)):
    x=summ(recs,s0(recs,DR));ref=fin.get(name,{}).get('S1')
    print(name,'table only: detection',x['f1'],'ranking',x['pair'],'error',x['mae'],'| S1 (with judge):',(ref['f1'],ref['pair'],ref['mae']) if ref else 'see combo')
