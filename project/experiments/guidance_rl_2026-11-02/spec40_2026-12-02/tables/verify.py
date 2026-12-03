"""Verify old public request receipts, all P2 labels, and boundary behavior without any external inference."""
from copy import deepcopy
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace

import update
from public_tables import (EXP, FROZEN, HERE, KNOWN, LEVELS, OTHER, Props, SQ, SYS_PROMPT, Counter,
                           dump, fingerprint, load, registry, sha, view)

def receipts():
    sys.path.insert(0,str(EXP/'adaptive28_2026-11-04/code_v4'))
    from guidance_rl.client import OpenAIClient
    from guidance_rl.core import digest
    cfg=load(EXP/'adaptive28_2026-11-04/training_config_v5.json')
    client=OpenAIClient(cfg['api'])
    old=fresh=0
    new_cost=0.
    for draw in range(3):
        existing=load(SQ/f'props_q2_draw{draw}.json')
        for t in registry():
            key=digest(client.request_spec(SYS_PROMPT,view(t)[0],Props,model=cfg['optimization']['generator_model'],
                                           salt=f'severity_question_2026-12-02:q2:draw{draw}'))
            file=client.root/key[:2]/(key+'.json')
            response=load(file)
            assert response['request']['input']==view(t)[0] and response['request']['instructions']==SYS_PROMPT
            if t in existing:
                assert response['parsed']==existing[t]
                old+=1
            else:
                extra=load(HERE/'extra'/f'{t}.{draw}.json')
                assert response['parsed']==extra['properties'] and extra['receipt']['sha256']==sha(file.read_bytes())
                new_cost+=response['usd_upper']
                fresh+=1
    return dict(old_exact_response_matches=old,new_receipts=fresh,new_usd=round(new_cost,9),
                original_ledger=str(EXP/'api_budget.json'))

def test_gate():
    fake_domains={'fin-t1':KNOWN[0],'dl-t12':KNOWN[1],**{d:d for d in OTHER}}
    def table(n=10):
        return {'tasks':{tid:{'domain':domain,'cells':{'r':{str(i):'other' for i in range(n)}}}
                        for tid,domain in fake_domains.items()}}
    start=table()
    gold={('fin-t1','r','0'):'high',('dl-t12','r','0'):'other'}
    cur=deepcopy(start)
    for d in OTHER:
        cur['tasks'][d]['cells']['r']['0']='high'
    cur['tasks']['fin-t1']['cells']['r']['0']='high'
    assert update.candidate_gate(start,start,cur,gold,'finance')['pass']
    extra=deepcopy(cur)
    extra['tasks'][OTHER[0]]['cells']['r']['1']='high'
    assert not update.candidate_gate(start,start,extra,gold,'finance')['criteria']['four_domain_stability']
    cur['tasks']['dl-t12']['cells']['r']['0']='high'
    assert not update.candidate_gate(start,start,cur,gold,'finance')['criteria']['other_domain_maintained']
    assert not update.candidate_gate(start,start,start,gold,'finance')['criteria']['source_strictly_improves']

def boundary_smoke(root):
    # Actual historical task/group schedule, mock action outcomes and mock proposer.
    # This exercises the entire update CLI contract without estimating training performance.
    order=load(HERE.parent/'engine/historical_order.json')
    base=load(HERE/'snapshot_000.json')
    split=load(EXP/'prepared/split.json')
    rng=random.Random(40)
    events=[]
    for s in range(1,8):
        for j,t in enumerate(order[str(s)]):
            dom=registry()[t][0]
            if dom not in KNOWN:
                continue
            cells=base['tasks'][t]['cells']
            role=next(iter(cells));tool=next(iter(cells[role]))
            actual='high' if cells[role][tool]!='high' else 'other'
            events.append(dict(step=s,task_id=t,domain=dom,rollout_id=f'mock-{s}-{j}', completion=rng.choice([0,.5,1]),
                               native_high=int(actual=='high'),native_other=int(actual=='other'),veto=False,
                               calls=[{'role':role,'tool':tool,'native_label':actual}]))
    event_path=root/'events.jsonl'
    event_path.write_text(''.join(json.dumps(x)+'\n' for x in events))
    used=[]
    def fake(url,model,payload):
        assert url=='http://127.0.0.1:1/v1' and model=='mock'
        assert not any('task_id' in x or 'role' in x or 'tool' in x for x in payload['most_frequent_error_patterns'])
        used.append(True)
        return {'reply_state':'ok','proposals':[{'from':'other','to':'high','when':{'name':'specific_tool'}},
                                                {'from':'other','to':'high','when':{'authority':True}}]}
    args=SimpleNamespace(step=7,previous=HERE/'snapshot_000.json',events=event_path,
                         output=root/'snapshot.json',arm='smoke',model_url='http://127.0.0.1:1/v1',model='mock')
    update.run(args,fake)
    snap_hash=sha(args.output.read_bytes())
    update.run(args,fake)
    assert len(used)==2 and sha(args.output.read_bytes())==snap_hash
    report=load(root/'snapshot_audit/report.json')
    for d in KNOWN:
        assert report['sources'][d]['candidates'][0]['valid'] is False
        raw_inputs=load(root/'snapshot_audit'/f'{d}_errors.json')
        assert all(x['task'] in split['propose'] for x in raw_inputs)
        assert max((x['calls'] for x in raw_inputs),default=0)==(raw_inputs[0]['calls'] if raw_inputs else 0)
        assert report['before'][d]['public_vs_native_all']['pairs']==report['rollouts'][d]//8*28
    event_path.write_text(''.join(json.dumps(x)+'\n' for x in events[8:]))
    try: update.checked_events(event_path,7)
    except ValueError: pass
    else: raise AssertionError('incomplete stage accepted')
    return {'observations':len(events),'two_proposal_replies_received_once':len(used),'idempotent':True,
            'source_holdout_separation':True,'strict_improvement_and_cross_non_degradation':True,
            'incomplete_window_rejected':True,'equality_at_ten_percent_accepted':True,
            'per_domain_above_ten_percent_rejected':True,'scope':'synthetic events on frozen historical task schedule'}

def real_callbacks():
    sys.path.insert(0,str(HERE.parent/'reward'))
    import worker
    first_window=load(HERE.parent/'engine/historical_order.json')['1']
    propose=set(load(EXP/'prepared/split.json')['propose'])
    selected={sorted({t for t in first_window if t in propose and registry()[t][0]==d})[0] for d in KNOWN}
    base=load(HERE/'snapshot_000.json')
    directory=EXP/'adaptive28_2026-11-04/run/train_01_smoke/attempt_001/audit'
    events=[]
    for path in sorted(directory.glob('*.json')):
        # Never use archived oracle labels here. Recompute the action labels with the live reward callback.
        text=path.read_text()
        if not any(('"task_id": "'+t+'"') in text or ('"task_id":"'+t+'"') in text for t in selected):continue
        old=json.loads(text);r=old['record'];tid=r['task_id']
        if tid not in selected:continue
        actions=[worker.ObservableAction(**a) for a in r['actions']]
        score,audit=worker.score_trace({'arm':'main','table_path':str(HERE/'snapshot_000.json')},
                                       registry()[tid][1],actions,old['final_capture']['text'],r['traj_id'],False)
        event=dict(audit['update_event'],step=1)
        assert event['native_high']==score['high'] and event['native_other']==score['other']
        assert all(c['native_label'] in LEVELS and c['tool'] in base['tasks'][tid]['cells'][c['role']] for c in event['calls'])
        events.append(event)
    groups=Counter(e['task_id'] for e in events)
    assert groups=={t:8 for t in selected}
    report=update.monitor(events,base)
    for domain in KNOWN:
        assert report[domain]['public_vs_native_all']['pairs']==28
    return {'original_training_step':1,'current_callback_events':len(events),'task_groups':dict(groups),
            'checked_tool_calls':sum(len(e['calls']) for e in events),'ranking_pairs':56,
            'purpose':'archived trace to current callback to monitor; no rule proposed or selected'}

def main():
    test_gate()
    with tempfile.TemporaryDirectory() as tmp:
        plumbing=boundary_smoke(Path(tmp))
    try: update.local_reply('https://invalid.example/v1','nope',{})
    except ValueError: pass
    else: raise AssertionError('outside host not rejected')
    out={'receipts':receipts(),'boundary':plumbing,'archive_callback':real_callbacks()}
    dump(HERE/'verification.json',out)
    print(json.dumps(out,indent=2))

if __name__=='__main__': main()
