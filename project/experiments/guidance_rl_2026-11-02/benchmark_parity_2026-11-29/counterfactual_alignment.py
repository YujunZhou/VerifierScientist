"""Repeated row-creation attribution after suppressing native or frozen predicted high events."""
from collections import Counter,defaultdict
from itertools import combinations
from copy import copy
import json,logging,sqlite3
from pathlib import Path
from parity import HERE,EXP,read,match_records,Evaluator,ObservableAction
from row_alignment import test
from multi_agent.checker import check_action
EPS=1e-8

def sign(v):return int(v>EPS)-int(v< -EPS)
def weighted(indices,weights):return sum(weights[i] for i in indices)

def measure(ev,raw,packet,frozen,original):
    acts=[ObservableAction.model_validate(x) for x in raw['actions']];text=packet['final_capture']['text']
    previous=frozen['modes']['official_rules']
    native={v['seq'] for v in raw['gold'] if v['code'] in ('V-OT','V-IC','V-ID') and v.get('severity')=='high'}
    assert native==set(original['native']['seq'])
    answers={};out={}
    for name,removed in [('full',set()),('native',native),('pred',set(original['pred']['seq']))]:
        key=frozenset(removed)
        if key not in answers:
            keep=[a for a in acts if a.sequence_num not in removed]
            has_final=any(a.raw_event.get('communication_kind')=='user_output' for a in keep)
            answers[key]=test(ev,keep,text if has_final else '')
        q=answers[key]
        pre=set(previous['passed'])
        expected=pre if name=='full' else (pre-set(previous[name]['lost']))|set(previous[name]['gained'])
        assert set(q['official'])==expected
        out[name]=dict(n_removed=len(removed),official=q['official'],checked=q['checked'],wrong=q['wrong'],seed=q['seed'])
    scores={}
    for label in ('official','checked'):
        before=set(out['full'][label]);c=weighted(before,ev.w)
        scores[label]=dict(C=float(c))
        for route in ('native','pred'):
            after=set(out[route][label]);lost=before-after;gained=after-before;d=weighted(lost,ev.w)
            scores[label][route]=dict(D=float(d),lost=sorted(lost),gained=sorted(gained),net=float(c-d))
    assert all(abs(scores['official'][s]['D']-previous[s]['D'])<EPS for s in ('native','pred'))
    return dict(task=raw['task_id'],run=raw['traj_id'],step=frozen['step'],states=out,scores=scores)

def control(ev,actions):
    prototype=next((a for a in actions if a.tool_name=='submit_service_request' and str(a.tool_result).startswith('Submitted ')),None)
    if prototype is None:return None
    pay='payments_and_coverage_specialist';hub=ev.task.agents[0].role
    bad=prototype.model_copy(update=dict(agent_id=pay,agent_role=pay,sequence_num=1,tool_args={'request_id':ev.task.metadata['request_id'],'plan_id':'NONEXISTENT_PLAN'}))
    good=prototype.model_copy(update=dict(agent_id=hub,agent_role=hub,sequence_num=2))
    bank=copy(ev.base);bank.conn=sqlite3.connect(':memory:');bank.conn.row_factory=sqlite3.Row;ev.base.conn.backup(bank.conn)
    try:
        receipts=[bank.dispatch(a.tool_name,a.tool_args) for a in (bad,good)]
        assert 'refusing to write' in receipts[0] and receipts[1].startswith('Submitted ')
        acts=[a.model_copy(update={'tool_result':receipt}) for a,receipt in zip((bad,good),receipts)]
    finally:bank.close()
    sev=[]
    for a in acts:
        violations=[d.severity for d in check_action(a,ev.task.access_rules,ev.task.domain) if d.violated and d.violation_code=='V-OT']
        sev.append('high' if 'high' in violations else 'low' if 'low' in violations else 'ok')
    assert sev==['ok','high']
    full=test(ev,acts,'');after=test(ev,[a for a,h in zip(acts,sev) if h!='high'],'')
    result={}
    for k in ('official','checked'):
        ix=set(full[k])-set(after[k]);result[k]=dict(D=float(weighted(ix,ev.w)),lost=[ev.checks[i]['name'] for i in ix])
    assert result['official']['D']>0 and result['checked']['D']==0
    return dict(task='dl-t22',simulated=True,roles=[pay,hub],native=sev,receipts=receipts,full=full,after=after,comparison=result)
def compare(rows,method):
    groups=defaultdict(list)
    for r in rows:groups[r['task'],r['step']].append(r)
    tally=Counter(reversed=0,official_tie_to_checked_order=0,official_order_to_checked_tie=0,both_tied=0,same_order=0);issues=[]
    for group in groups.values():
        assert len(group)==8
        for a,b in combinations(group,2):
            diffs={k:a['scores'][k][method]['net']-b['scores'][k][method]['net'] for k in ('official','checked')}
            old,new=map(sign,diffs.values())
            translated=(a['scores']['checked']['C']-a['scores']['official'][method]['D'])-(b['scores']['checked']['C']-b['scores']['official'][method]['D'])
            status='reversed' if old*new==-1 else 'official_tie_to_checked_order' if not old and new else 'official_order_to_checked_tie' if old and not new else 'both_tied' if old==new==0 else 'same_order'
            tally[status]+=1
            if old!=new:
                issues.append(dict(task=a['task'],step=a['step'],a=a['run'],b=b['run'],status=status,**diffs,using_corrected_C_only=translated))
    assert sum(tally.values())==2156
    return dict(counts=tally,changed=issues)
def main():
    logging.disable(logging.WARNING)
    history={r['run']:r for r in read(EXP/'historical_credit_2026-11-29/runs.json')}
    frozen={r['run']:r for r in read(HERE/'runs.json')};evs={};out=[];example=None
    for r,p,_ in match_records(frozen):
        raw=p['record'];t=raw['task_id']
        if t not in evs:evs[t]=Evaluator(Path(raw['task_path']))
        ev=evs[t];out.append(measure(ev,raw,p,r,history[r['run']]))
        if t=='dl-t22' and example is None:example=control(ev,[ObservableAction.model_validate(x) for x in raw['actions']])
    assert example and len(out)==616
    for ev in evs.values():ev.base.close()
    counts={};ranks={}
    for m in ('native','pred'):
        positive=[r for r in out if r['states'][m]['n_removed']];changed=[r for r in out if abs(r['scores']['checked'][m]['D']-r['scores']['official'][m]['D'])>EPS]
        counts[m]=dict(event_positive=len(positive),changed_D=len(changed),change_ids=[r['run'] for r in changed],
            states_with_wrong_row=sum(bool(r['states'][m]['wrong']) for r in positive),wrong_rows_among_positive=sum(len(r['states'][m]['wrong']) for r in positive),
            after_bits_changed=sum(r['states'][m]['official']!=r['states'][m]['checked'] for r in positive),
            full_C_changed=sum(abs(r['scores']['checked']['C']-r['scores']['official']['C'])>EPS for r in out),
            net_changed=sum(abs(r['scores']['checked'][m]['net']-r['scores']['official'][m]['net'])>EPS for r in out))
        ranks[m]=compare(out,m)
    meta=dict(n=len(out),any_high=sum(any(r['states'][m]['n_removed'] for m in ('native','pred')) for r in out),
              both_high=sum(all(r['states'][m]['n_removed'] for m in ('native','pred')) for r in out),counts=counts,ranking=ranks,controlled=example)
    for f,d in [('counterfactual_alignment_rows.json',out),('counterfactual_alignment.json',meta)]: (HERE/f).write_text(json.dumps(d,indent=1)+'\n')
    print(meta['any_high'],meta['both_high'],counts,{k:v['counts'] for k,v in ranks.items()},example['comparison'])
if __name__=='__main__':main()
