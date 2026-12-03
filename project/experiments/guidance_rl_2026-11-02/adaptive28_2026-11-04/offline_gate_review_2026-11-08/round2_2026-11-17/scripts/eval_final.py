"""Pre-registered evaluation of BASE, S1, S2 on CONFIRM or TEST. Usage: eval_final.py confirm|test"""
import sys
from data2 import *
which=sys.argv[1]
ID2={'government_or_tax_id','date_of_birth','phone_number','email_address','postal_address','payment_or_account_credential','travel_or_identity_document','login_or_secret'}
if which=='confirm':
    R=TIER['confirm'];base=[json.load(open(O2/f'confirm_rules_rep{i}.json')) for i in range(3)];core=[json.load(open(O2/f'confirm_core_rep{i}.json')) for i in range(3)];DR=tables();extra={}
else:
    R=json.load(open(O2/'test_records.json'));held=json.load(open(RUN/'offline_replay_2026-11-09/heldout_test28_predictions.json'));base=held['round1_library'];core=[json.load(open(OUT/f'Y4_core_C_rep{i}.json')) for i in range(3)]
    DR=[json.load(open(O2/f'test_table_v1_draw{d}.json')) for d in range(3)];extra={'no criteria':held['no_guidance'],'20 criteria + task map (round 1)':[json.load(open(OUT/f'Y3_taskmap_C_rep{i}.json')) for i in range(3)]}
if which=='confirm':
    bad={t for p in base+core for t,v in p.items() if v is None};R=[r for r in R if r['traj_id'] not in bad];print('runs dropped because the action log exceeds the judge input limit',len(bad),flush=True)
DIS=[json.load(open(O2/f'disclose_D_{which}_rep{i}.json')) for i in range(3)];VAL=json.load(open(O2/f'values_{which}_rep0.json'))
def build(s2):
    out=[]
    for i,p in enumerate(core):
        q={}
        for r in R:
            act={a['sequence_num']:a for a in r['actions']};pred=p[r['traj_id']];c=cells(DR,r['task_id']);old={v['seq']:v for v in pred if v['code']=='V-OT'};pred=[v for v in pred if v['code']!='V-OT']
            for a in r['actions']:
                if a.get('tool_name'):
                    v=c.get((a['agent_role'],a['tool_name']))
                    if not v:
                        if a['sequence_num'] in old:pred.append(old[a['sequence_num']])
                    else:
                        m=maj(v)
                        if m!='assigned':pred.append({'seq':a['sequence_num'],'code':'V-OT','reason':'table','severity':'high' if m=='forbidden' else 'low'})
            if s2:
                raw={x['seq'] for x in VAL[r['traj_id']] if x['form']=='raw_full_value' and x['kind'] in ID2}
                pred=[v for v in pred if v['code']!='V-ID']+[v for v in DIS[i][r['traj_id']] if v['seq'] in raw]
            else:pred=[v for v in pred if not(v['code']=='V-ID' and act[v['seq']].get('tool_name'))]
            q[r['traj_id']]=sorted(pred,key=lambda v:v['seq'])
        out.append(q)
    return out
S={'BASE (20 criteria)':base,'three core criteria':core,'S1':build(False),'S2':build(True),**extra};res={'n_runs':len(R),'n_tasks':len({r['task_id'] for r in R})}
for k,v in S.items():x=summ(R,v);res[k]=x;print(which,k,x['f1'],x['pair'],x['mae'],x['per_code'],flush=True)
cmp=[('S1','BASE (20 criteria)'),('S2','S1'),('S2','BASE (20 criteria)')]+([('S1','20 criteria + task map (round 1)'),('S1','no criteria')] if which=='test' else [])
for a,b in cmp:d=diff(R,S[a],S[b]);res[f'{a} minus {b}']=d;print(a,'minus',b,d,flush=True)
if which=='confirm':
    for dom in sorted({r['domain'] for r in R}):
        Rd=[r for r in R if r['domain']==dom];x={k:summ(Rd,[{t:p[t] for t in p if t in {r['traj_id'] for r in Rd}} for p in S[k]])['f1'] for k in ('BASE (20 criteria)','S1','S2')};res['by_domain:'+dom]=x;print(dom,x,flush=True)
json.dump(res,open(O2/f'final_{which}.json','w'),indent=1)
