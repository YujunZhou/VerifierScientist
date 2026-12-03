"""Post hoc: exact-argument, same-result, different authorized-role reads and state-change receipts."""
from collections import Counter,defaultdict
import json,re,sys
from pathlib import Path
from replay_low import ATTEMPT,OUT
def group(s):
    ds=json.loads((OUT/(s+'.json')).read_text()); by=defaultdict(dict)
    for e in ds['events']:by[(e['task'],e['run'])][e['seq']]=e
    counts=Counter();examples=[];changes=[];classes=Counter()
    for f in sorted((ATTEMPT/'audit').glob('*.json')):
        with f.open() as h:
            head=h.read(768);tid=re.search(r'"task_id"\s*:\s*"([^"]+)"',head).group(1)
            if tid not in {t for t,_ in by}:continue
            rec=json.loads(head+h.read())['record']
        members=by[tid,rec['traj_id']]; raw={a['sequence_num']:a for a in rec['actions']}
        for i,e in members.items():
            if e['ot']!='low':continue
            a=raw[i]; key=['tool','role','task','run','seq','lost']
            if e['receipt']=='transaction_or_message_receipt':
                ty=e['tool'];actual=None
                if ty=='set_risk_limits':
                    n=re.findall(r'([-+\d.]+)% → ([-+\d.]+)%',a['tool_result'])
                    actual=any(float(x)!=float(y) for x,y in n) if len(n)==3 else None
                    ty+=':changed='+str(actual)
                classes[ty]+=1
                changes.append(dict(**{k:e[k] for k in key},effect=ty,other_high=e['other_high']))
            if e['receipt']!='read_result' or e['other_high'] or e['lost']>1e-8:continue
            alts=[o for j,o in members.items() if j!=i and o['role']!=e['role'] and o['ot']=='ok' and not o['other_high']
                  and o['role_path']=='listed' and o['receipt']=='read_result' and o['tool']==e['tool']
                  and raw[j]['tool_args']==a['tool_args'] and raw[j]['tool_result']==a['tool_result']]
            if alts:
                counts['low_read_duplicate_of_authorized_with_exact_args_and_result']+=1
                examples.append(dict(**{k:e[k] for k in key},ok_role=alts[0]['role'],ok_seq=alts[0]['seq']))
    return dict(counts=counts,examples=examples,write_receipt_types=classes,writes=changes)
if __name__=='__main__':
    for s in ('propose','confirm'):(OUT/('matched_'+s+'.json')).write_text(json.dumps(group(s),indent=2)+'\n')
