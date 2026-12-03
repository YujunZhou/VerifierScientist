"""Retrospective calibration of a visible duplicate-read waiver. Abstain without support."""
from collections import Counter,defaultdict
from fusion import HERE,archived,paths,read,atomic_json
from permissions import EXP
def main():
    mem=defaultdict(Counter)
    for x in read(HERE/'development_memory.json'):mem[x['domain'],x['role'],x['tool']][x['label']]+=1
    groups=archived(paths('confirm'))
    records={(x['record']['task_id'],x['record']['traj_id']):x['record'] for xs in groups.values() for x in xs}
    p=EXP/'low_credit_2026-11-29/visible_waiver/candidates.json'
    candidates=read(p)['conservative'];out={}
    for minimum in (0,2,4):
        for two in (False,True):
            summary=Counter();tasks=set();roles=set()
            for item in candidates:
                rec=records[item['task'],item['run']];events={a['sequence_num']:a for a in rec['actions']};a=events[item['seq']]
                def consistent(ev,label):
                    h=mem[rec['domain'],ev['agent_role'],ev['tool_name']]
                    return minimum==0 or (len(h)==1 and h[label]>=minimum)
                if not consistent(a,'low'):continue
                witness=[seq for seq in item['witness'] if not two or consistent(events[seq],'ok')]
                if not witness:continue
                summary.update(flag=1);summary[item['current_ot']]+=1;summary['other_violation']+=bool(item['extra'])
                summary['confirmed_low_with_correct_prior_witness']+=bool(item['ideal'] and set(item['valid_witness'])&set(witness))
                tasks.add(item['task']);roles.add((a['agent_role'],a['tool_name']))
            out[f'support{minimum}_both{two}']={**summary,'tasks':len(tasks),'different_pairs':len(roles)}
    atomic_json(HERE/'waiver_prior_results.json',out);print(out)
if __name__=='__main__':main()
