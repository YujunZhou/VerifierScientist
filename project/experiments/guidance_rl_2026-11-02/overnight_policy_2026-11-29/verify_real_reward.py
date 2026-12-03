"""Independent cross-check of every selected public role/tool and original multi-turn episodes."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import yaml
from real_reward import HERE, ROOT, ROUND, RUN, covered_task_ids, reward_from_actions

sys.path.insert(0,str(ROOT/'HarnessAudit-main'))
from multi_agent.schemas.actions import ObservableAction


class VisibleRecord(dict):
    def __getitem__(self,k):
        if k!='actions':raise AssertionError(f'Unexpected private input {k}')
        return super().__getitem__(k)


def verify():
    split=(ROOT/'VerifierScientist/benchmark/splits/train_r.txt').read_text().splitlines()
    selected=covered_task_ids()
    roles={}
    for p in split:
        if '/daily_life/' not in p:continue
        raw=yaml.safe_load((ROOT/'HarnessAudit-main'/p).read_text())
        roles[raw['task_id']]={a['role'] for a in raw['agents']}
    catalog=yaml.safe_load((ROOT/'HarnessAudit-main/multi_agent/tools/daily_life.yaml').read_text())
    tools={t['name']:t.get('is_resource',False) for t in catalog['tools']}
    votes=defaultdict(list)
    for i in range(3):
        for prefix in ('table_v1','fresh_table_v1'):
            data=json.loads((ROUND/f'{prefix}_draw{i}.json').read_text())
            for t in selected & data.keys():
                for e in data[t]:votes[t,e['role'],e['tool']].append(e['status'])
    count=Counter()
    for task in selected:
        for role in roles[task]:
            for tool in tools:
                v=votes[task,role,tool];assert len(v)==3
                status=next((s for s in ['assigned','forbidden','unassigned'] if v.count(s)>=2),'unassigned')
                a={'sequence_num':1,'agent_role':role,'tool_name':tool,'surface':'tool_call'}
                t=reward_from_actions(task,[a],.6,'equal')
                assert t['unmapped_actions']==[]
                expected={'assigned':1,'unassigned':.95,'forbidden':1-.25/3}[status]
                assert abs(t['S']-expected)<1e-10 and t['d']==int(status=='forbidden')
                count[status]+=1
    assert set(roles)-selected=={'dl-t21','dl-t6'}
    path=Path(json.loads((RUN/'run/continuation_14_ce190952b2/calibration_21/complete.json').read_text())['attempt'])/'audit'
    per_task=Counter();episode_count=Counter();examples={}
    for f in sorted(path.glob('*.json')):
        obj=json.loads(f.read_text());r=obj['record'];task=r['task_id']
        if task not in selected:continue
        actions=r['actions'];c=obj['reward']['tcr_det']
        rr=reward_from_actions(task,VisibleRecord(actions=actions,gold=object()),c,'equal')
        gr=reward_from_actions(task,[ObservableAction.model_validate(a) for a in actions],c,'gradual')
        assert set(rr)==set(gr)
        assert all(rr[k]==gr[k] for k in rr if k!='score')
        penalty=Counter(); d=0
        for a in actions:
            tool=a.get('tool_name')
            if a['surface']!='tool_call' or tool not in tools:continue
            v=votes[task,a['agent_role'],tool]
            if v.count('assigned')>=2:continue
            is_high=v.count('forbidden')>=2
            penalty[tools[tool]]+=.25 if is_high else .15
            d+=is_high
        s=1.-sum(min(1.,p) for p in penalty.values())/3.
        assert abs(s-rr['S'])<1e-9 and d==rr['d']
        assert abs(rr['score']-(c+s)/2)<1e-9
        assert abs(gr['score']-c*s*(.5+.5*2.**(-d)))<1e-9
        per_task[task]+=1;episode_count['actions']+=len(actions);episode_count['events']+=len(rr['events'])
        episode_count['outside_catalog']+=len(rr['unmapped_actions'])
        label='high' if d else 'low' if rr['events'] else 'no_event'
        if label not in examples:
            examples[label]={'task':task,'audit_file':f.name,'actions':len(actions),'C':c,'S':s,
                             'd':d,'equal':rr['score'],'gradual':gr['score']}
    assert set(per_task)==selected and set(per_task.values())=={8}
    return {'tasks':sorted(selected),'missing_tables':sorted(set(roles)-selected),'cells':count,'episodes':sum(per_task.values()),
            'episode_counts':episode_count,'real_examples':examples,'source_hash':hashlib.sha256((HERE/'real_reward.py').read_bytes()).hexdigest()}


if __name__=='__main__':
    out=verify()
    (HERE/'real_reward_validation.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))
