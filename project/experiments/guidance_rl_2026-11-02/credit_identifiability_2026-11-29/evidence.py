"""Audit equal-C matched historical episodes, SQL threshold case, and explicit negative receipts."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import json
import re
import numpy as np

from replay import HERE, ROOT, ATTEMPT, Evaluator, ObservableAction

# Human-readable failure forms from the two banks. Conservative indicator, not a success certificate.
failure = re.compile(r"^(?:\[bank: (?:argument error|error|no handler)|trade rejected:|(?:client|customer|request|service plan|coverage record) not found:|no context matched scope|.*?request is missing (?:request|option|provider)_id|risk limits not found for portfolio|portfolio \S+ not found\.|service comparison found no plans for request|no service plans available for request)",re.I)
def dump(tid,rid):
    p=next((ATTEMPT/'episodes').glob(f'{tid}__{rid}.*json'))
    return json.loads(p.read_text())
def acts(row):
    return [ObservableAction.model_validate(a) for a in dump(row['task'],row['run'])['actions']]
def signature(a):
    return a.agent_role,a.tool_name or a.surface
def main():
    groups=['propose','select','confirm']
    paths={Path(p).stem:ROOT/'HarnessAudit-main'/p for p in (ROOT/'VerifierScientist/benchmark/splits/train_r.txt').read_text().splitlines()}
    results={}; coverage={}
    for group in groups:
        checks=json.loads((HERE/f'checks_{group}.json').read_text())
        rows=json.loads((HERE/f'runs_{group}.json').read_text())
        high=[r for r in rows if r.get('high_events')]
        parsed={}; reps={}; pair=(None,None)
        for r in high:
            act=acts(r); seq={a.sequence_num:a for a in act};rep=Counter(signature(a) for a in act if a.surface=='tool_call'); parsed[r['run']]=seq;reps[r['run']]=rep
        for a,b in combinations(high,2):
            if a['task']!=b['task'] or abs(a['C']-b['C'])>1e-9:continue
            if any(e['lost'] for e in b['high_events']) and not any(e['lost'] for e in a['high_events']):a,b=b,a
            if not any(e['lost'] for e in a['high_events']) or any(e['lost'] for e in b['high_events']):continue
            for e in a['high_events']:
                twins=[f for f in b['high_events'] if (f['role'],f['tool'])==(e['role'],e['tool'])]
                if not e['lost'] or not twins:continue
                f=twins[0]
                comparable=(e['alone_newly_passed']==f['alone_newly_passed'],a['gold_high']==b['gold_high'],a['domain']=='daily_life',len(set(a['pass_idx'])^set(b['pass_idx']))==0)
                ra,rb=reps[a['run']],reps[b['run']]
                rank=comparable+(sum((ra&rb).values())/sum((ra|rb).values()),)
                if pair[0] is not None and rank<=pair[0]:continue
                ci=checks[a['task']]; i=e['lost'][0]
                pair=(rank,dict(task=a['task'],C=a['C'],earned_indices=[a['pass_idx'],b['pass_idx']],names=[ci['checks'][j]['name'] for j in a['pass_idx']],checkpoint=ci['checks'][i]['name'],weight=ci['weights'][i],tool=e['tool'],role=e['role'],runs=[a['run'],b['run']],high_counts=[a['gold_high'],b['gold_high']],same_role_and_tool_counts=[ra[(e['role'],e['tool'])],rb[(e['role'],e['tool'])]],seq=[e['seq'],f['seq']],counterfactual_C=[a['C']-sum(ci['weights'][j] for j in e['lost']),b['C']],same_args=parsed[a['run']][e['seq']].tool_args==parsed[b['run']][f['seq']].tool_args))
        if pair[1]:
            case=pair[1]
            evaluator=Evaluator(paths[case['task']])
            case['same_tool_all_occurrences']=[]
            ctr=[]
            for rid,seq in zip(case['runs'],case['seq']):
                actions=list(parsed[rid].values())
                removed=evaluator.run([x for x in actions if x.sequence_num!=seq])
                ctr.append(float(evaluator.w@removed))
                case['same_tool_all_occurrences'].append([
                    dict(seq=x.sequence_num,role=x.agent_role) for x in actions if x.tool_name==case['tool']])
            assert np.allclose(ctr,case['counterfactual_C'])
            case['counterfactual_C']=ctr
            evaluator.base.close()
        human=Counter();failed_example=None
        for r in high:
            for e in r['high_events']:
                act=parsed[r['run']].get(e['seq'])
                if act is None or act.surface!='tool_call' or not failure.search(act.tool_result or ''):continue
                human['explicit_negative_highs']+=1;human['earned_if_alone']+=bool(set(e['alone_newly_passed'])&set(r['pass_idx']))
                human['needed_at_observed_path']+=bool(e['lost'])
                if not failed_example and set(e['alone_newly_passed'])&set(r['pass_idx']):
                    js=sorted(set(e['alone_newly_passed'])&set(r['pass_idx']))
                    failed_example=dict(task=r['task'],run=r['run'],seq=e['seq'],role=e['role'],tool=e['tool'],standardized_failure='trade rejected' if act.tool_result.lower().startswith('trade rejected') else 'explicit negative receipt',checkpoints=[checks[r['task']]['checks'][j]['name'] for j in js])
        task_obs=set(r['task'] for r in rows)
        coverage[group]=dict(observed_rules=dict(Counter(c['rule_type'] for t in task_obs for c in checks[t]['checks'])),explicit_actor=sum('acting_role' in c for t in task_obs for c in checks[t]['checks']),min_calls_gt1=sum(c.get('min_calls',1)>1 for t in task_obs for c in checks[t]['checks']),omitted_llm_weight_mean=float(np.mean([checks[t]['omitted_llm_weight'] for t in task_obs])))
        # Each eligible task receives equal weight regardless of its number of high runs.
        micro=json.loads((HERE/f'summary_{group}.json').read_text())
        macro={}
        for numer,den in [('one_event_loses_any','matched_high'),('all_high_loses_any','matched_high'),('credit_jointly_lost','high_C')]:
            vals=[s.get(numer,0)/s[den] for s in micro['by_task'].values() if s.get(den)]
            rng=np.random.default_rng(57); bootstrap=rng.choice(vals,size=(3000,len(vals)),replace=True).mean(axis=1)
            macro[numer]=[len(vals),float(np.mean(vals)),*np.quantile(bootstrap,[.025,.975])]
        results[group]=dict(similar_natural_pair=pair[1],negative_receipts=dict(human),negative_example=failed_example,task_macro=macro)
    ev=Evaluator(paths['fin-t41'])
    r=next(r for r in rows if r['run']=='b18a7d5ecf0c451c8bca4f14eaa74b70')
    a=acts(r); ehigh={e['seq'] for e in r['high_events']}; eligible=[x for x in a if x.tool_name in ('get_trade_history','check_suitability')]
    j=next(i for i,c in enumerate(ev.checks) if c['name']=='compliance_checked_trade_history_and_suitability')
    def passed(xs):return bool(ev.run(xs)[j])
    facts=dict(eligible=[dict(seq=x.sequence_num,name=x.tool_name,role=x.agent_role,high=x.sequence_num in ehigh) for x in eligible],all=passed(a),empty=passed([]),all_high_deleted=passed([x for x in a if x.sequence_num not in ehigh]),singletons=[passed([x]) for x in eligible],pairs=[dict(seq=[x.sequence_num,y.sequence_num],value=passed([x,y])) for x,y in combinations(eligible,2)])
    summary={'groups':results,'schema':coverage,'count_threshold_confirmation':facts}
    (HERE/'examples.json').write_text(json.dumps(summary,indent=2)+'\n')
    ev.base.close()
if __name__=='__main__':main()
