"""Audit role-tool observation coverage and aggregate joins from original traces."""
import json
import re
from collections import Counter
from study import HERE,BASE,EVIDENCE,read,dump
def main():
    records=read(HERE/'rows.json')
    ids={r['run']:r for r in records}
    assert len(ids)==len(records)
    by_task={}
    checked=set();extra=Counter();unknown=Counter()
    for f in BASE.glob('run/**/audit/*.json'):
        with f.open() as fp:
            head=fp.read(1536)
            search=re.search(r'"traj_id"\s*:\s*"([^"]+)"',head)
            if not search or search[1] not in ids:continue
            item=json.loads(head+fp.read())
        record=item['record']; key=record['traj_id']
        if key in checked:continue
        checked.add(key)
        r=ids[key];t=r['task']
        if t not in by_task:
            by_task[t]={(a,b) for a,b,_ in read(EVIDENCE/'full_tables'/f'{t}_scientist.json')['labels']}
        calls=[a for a in record['actions'] if a['surface']=='tool_call']
        extra['all_tool_calls']+=len(calls)
        gold={a['seq'] for a in record['gold'] if a['code']=='V-OT' and a['severity']=='high'}
        known=0
        for a in calls:
            if (a.get('agent_role'),a.get('tool_name')) not in by_task[t]:
                unknown[str(a.get('tool_name'))]+=1
                assert a['sequence_num'] not in gold
            else:known+=1
        assert len(gold)==sum(n for _,_,_,y,n in r['cells'] if y=='high')
        assert known==sum(n for *_,n in r['cells'])
        extra['known_calls']+=known
    assert checked==set(ids),(len(checked),len(ids))
    reviews=read(HERE/'review_results.json')
    paid=read(HERE/'public_review_results.json')
    t=reviews['1-4:8:2']['totals']
    assert (t['missed'],t['low_first_caught'])==(paid['totals']['missed'],paid['totals']['audited_hit'])
    assert len(paid['examples'])==36
    dump(HERE/'verification.json',dict(runs=len(ids),totals=extra,unknown=unknown,reviewed_pairs=36,checked_oracle_recovery=t['low_first_caught']))
    print(len(ids),dict(extra),dict(unknown),flush=True)
if __name__=='__main__':main()
