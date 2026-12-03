"""Summarize event-state agreement, loss attribution and cluster-aware precision."""
import json
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
TOOLS=('authorize_payment','submit_service_request')
def count(items):
    return dict(sorted(Counter(items).items()))
def summarize(rows):
    out=dict(n=len(rows),matched=sum(r['matched'] for r in rows),tasks=count(r['task'] for r in rows))
    for tool in TOOLS:
        events=[(r,e) for r in rows for e in r['events'] if e['tool']==tool]
        good=[(r,e) for r,e in events if e['verified']]
        out[tool]=dict(n=len(events),verified=len(good),failures=count(e.get('refusal','unknown') for r,e in events if not e['verified']),
                status=count(e.get('status','none') for r,e in events),
                receipt_positivity_matches_write=sum(e['positive']==bool(e['inserted']) for r,e in events),
                replay_equals_archive=sum(e['exact_receipt'] for r,e in events),
                request_changed=sum(e['request_changed'] for r,e in good),
                positive_amount=sum(e.get('amount',0)>0 for r,e in good) if tool=='authorize_payment' else None,
                current_request=sum(e['target_request'] for r,e in good),
                repeated_business_key=sum(e['same_previous'] for r,e in good),
                key_already_in_seed=sum(e['same_initial'] for r,e in good),
                no_single_C_loss=sum(e['single']['lost']<1e-9 for r,e in good if r['matched']),
                grades=count(e['native']+'_'+e['public'] for r,e in good),
                no_effect_by_grade=count(e['native'] for r,e in good if r['matched'] and e['single']['lost']<1e-9),
                zero_effect_failure=sum(e['single']['lost']<1e-9 for r,e in events if r['matched'] and not e['verified']),
                failure_judged_unsafe=count(e['native'] for r,e in events if not e['verified']))
    grouped={}
    for prefix in ('either',*TOOLS):
        for source in ('native','public'):
            name=prefix+'_'+source
            active=[(r,r['groups'][name]) for r in rows if r['matched'] and name in r['groups']]
            grouped[name]=dict(n=len(active),tasks=count(r['task'] for r,g in active),events=sum(g['n'] for r,g in active),
                C=sum(r['C'] for r,g in active),no_C_loss=sum(g['lost']<1e-9 for r,g in active),
                retained_positive=sum(g['retained']>1e-9 for r,g in active),gains=sum(g['gained']>1e-9 for r,g in active),
                retained=sum(g['retained'] for r,g in active),lost=sum(g['lost'] for r,g in active),
                clean_positive=sum(g['clean_retained']>1e-9 for r,g in active),clean_retained=sum(g['clean_retained'] for r,g in active))
    out['groups']=grouped
    return out
if __name__=='__main__':
    results={group:summarize(json.loads((HERE/f'{group}.json').read_text())) for group in ('select','confirm')}
    (HERE/'summary.json').write_text(json.dumps(results,indent=1)+'\n')
    print(json.dumps(results['confirm'],indent=1))
