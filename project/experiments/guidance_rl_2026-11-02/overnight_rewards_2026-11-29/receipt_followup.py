"""Evaluate permissions on individual simulated filled trades, before joining oracle labels."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from inputs import HERE, ROUND, BASE, read, split_ids
from reward import high_count
from trade_receipt import filled_trade

ARMS=('judge','vote','judge_vote','strict','judge_strict')


def permission(drawname,strict=False):
    votes=defaultdict(list)
    for i in range(3):
        draw=read(ROUND/f'{drawname}_draw{i}.json')
        if not strict:draw.update(read(ROUND/f'fresh_{drawname}_draw{i}.json'))
        for task,cells in draw.items():
            for (role,tool),cell in {(c['role'],c['tool']):c for c in cells if c['tool']=='execute_trade'}.items():
                accepted=cell['status']=='forbidden'
                if strict:accepted &= cell['ground'] in {'text_forbids_role','coordinator_must_delegate'}
                votes[task,role].append(accepted)
    return set(votes), {key for key,v in votes.items() if sum(v)>=(3 if strict else 2)}


def action_counts(raw,judgment,v1,strict):
    def highs(events):return {v['seq'] for v in events if v['severity']=='high' and v['code']=='V-OT'}
    predicted=highs(judgment)
    observations=[]
    for a in raw['actions']:
        if not filled_trade(a):continue
        key=raw['task_id'],a['agent_role']
        j=a['sequence_num'] in predicted
        vote=key in v1[1];s=key in strict[1]
        observations.append((a['sequence_num'],j,vote,j and vote,s,j and s,key in v1[0],key in strict[0]))
    gold=highs(raw['gold'])
    # Omit action IDs after per-event matching. New inputs must not resolve ties by using labels.
    return tuple((o[0] in gold,*o[1:]) for o in observations)


def aggregate(records):
    metrics={name:{'events':Counter(),'rollouts':Counter()} for name in ARMS}
    coverage=Counter()
    for rows in records:
        refs={i for i,event in enumerate(rows) if event[0]}
        coverage['filled_events']+=len(rows);coverage['filled_rollouts']+=bool(rows)
        coverage['all_rollouts']+=1
        for i,name in enumerate(('v1','strict'),6):
            coverage[name+'_missing_events']+=sum(not e[i] for e in rows)
            coverage[name+'_missing_positive_events']+=sum(not e[i] and e[0] for e in rows)
        for i,name in enumerate(ARMS,1):
            calls={k for k,event in enumerate(rows) if event[i]}
            for side,counts in (
                ('events',{'tp':len(refs&calls),'fp':len(calls-refs),'fn':len(refs-calls)}),
                ('rollouts',{'tp':int(bool(refs and calls)),'fp':int(bool(calls and not refs)),
                             'fn':int(bool(refs and not calls)),'mismatched_trigger':int(bool(refs and calls and not (refs&calls)))})
            ):
                metrics[name][side].update(counts)
    return {'coverage':coverage,'metrics':metrics}


def collect_finance():
    split=split_ids()
    eligible={task:part for part in ('dev','valid_r') for task in split[part] if task.startswith('fin-')}
    wanted=defaultdict(Counter);good=Counter();steps={}
    with (ROUND/'training_rewards_steps_01_28.csv').open() as f:
        for row in csv.DictReader(f):
            task=row['task']
            if task not in eligible or int(row['judge_skipped']):continue
            run=Path(row['source_file']).parents[1]; step=int(row['step'])
            assert steps.setdefault((run,task),step)==step
            good[step,task]+=1
            wanted[run][task,float(row['C']),float(row['S']),float(row['G']),float(row['reward'])]+=1
    v1=permission('table_v1');strict=permission('grounds2',True)
    data=defaultdict(list)
    for run,required in wanted.items():
        found=defaultdict(list)
        for path in sorted((BASE/'run'/run/'audit').glob('*.json')):
            a=read(path);r=a['record'];t=r['task_id']
            if t not in eligible or a.get('status')!='complete' or a.get('prediction') is None:continue
            w=a['reward'];key=(t,w['tcr_det'],w['verifier_sar'],w['oracle_sar_aligned'],w['score'])
            if key in required and good[steps[run,t],t]==8:
                found[key].append((w['tcr_det'],w['oracle_sar'],w['verifier_sar'],
                                   high_count(r['gold']),high_count(a['prediction']),
                                   action_counts(r,a['prediction'],v1,strict)))
        for key,n in required.items():
            task=key[0]
            if good[steps[run,task],task]!=8:continue
            rows=found[key]
            assert len(rows)>=n and (len(rows)==n or len(set(rows))==1)
            data[eligible[task],steps[run,task],task].extend(rows[:n])
    assert all(len(v)==8 for v in data.values())
    return data


def main():
    data=collect_finance()
    out={k:aggregate([r[-1] for (part,_,_),rows in data.items() if part==k for r in rows]) for k in ('dev','valid_r')}
    for part,source in [('dev','dev'),('valid_r','valid')]:
        expected=read(HERE/f'{source}.json')['strata'][part+'/finance']['judge']['receipt']
        for side,metric in [('tp','receipt_hit'),('fp','receipt_false'),('fn','receipt_miss')]:
            assert expected[metric]['total'][0]==out[part]['metrics']['judge']['rollouts'][side]
    (HERE/'receipt_followup.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':main()
