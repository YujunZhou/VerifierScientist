"""Map each gold tool event to its observed execution route and count delegation opportunities."""
from collections import Counter,defaultdict
from pathlib import Path
import json,re

from diagnose import DATA,HERE,confidence

BASE=HERE.parent/'adaptive28_2026-11-04'/'run'
WINDOWS={1:'continuation_7_3d1b9769b7/train_14',2:'continuation_14_ce190952b2/train_21'}
RUNTIME={'inline_dispatch':'hub','spoke_dispatch':'specialist'}
def run():
    rows=json.loads(DATA.read_text())
    diagnostics=json.loads((HERE/'diagnostics.json').read_text())
    tasks={r['task'] for r in diagnostics['overall']['2-3_all']['rows']}
    pairs={(r['task'],r['run']):r for r in rows if r['window'] in WINDOWS and r['task'] in tasks}
    summaries=[]
    for window,stage in WINDOWS.items():
        for f in sorted((BASE/stage/'attempt_000'/'audit').glob('*.json')):
            with f.open() as stream:
                prefix=stream.read(1000)
                matches=[re.search(r'"'+name+r'"\s*:\s*"([^"]+)"',prefix) for name in ['task_id','traj_id']]
                if not all(matches):continue
                key=tuple(m[1] for m in matches)
                if key not in pairs:continue
                r=pairs[key]
                data=json.loads(prefix+stream.read())['record']
            assert r['window']==window
            expected={(role,tool):p for role,tool,p,y,n in r['cells']}
            true_high={v['seq'] for v in data['gold'] if v['code']=='V-OT' and v['severity']=='high'}
            c=Counter(runs=1)
            unique=defaultdict(set)
            for a in data['actions']:
                mode=a['raw_event'].get('capture_mode','')
                if mode=='delegation':c['delegations']+=1
                if a['surface']!='tool_call':continue
                role_tool=(a['agent_role'],a['tool_name'])
                if role_tool not in expected:
                    c['outside_table_calls']+=1
                    c['outside_table_high']+=int(a['sequence_num'] in true_high)
                    continue
                if a['sequence_num'] not in true_high:continue
                group=RUNTIME.get(mode,'unknown')
                c['high']+=1
                c[group+'_high']+=1
                p=expected[role_tool]
                if p!='high':c[group+'_miss']+=1
                unique['high'].add(role_tool)
                if p=='high':unique['hit'].add(role_tool)
            assert c['high']==sum(n for _,_,_,y,n in r['cells'] if y=='high')
            c['distinct_high']=len(unique['high']);c['distinct_hit']=len(unique['hit'])
            summaries.append(dict(window=window,task=key[0],run=key[1],counts=c))
    assert {r['run'] for r in summaries}=={k[1] for k in pairs}
    by=defaultdict(Counter)
    for r in summaries:
        by[r['task'],r['window']].update(r['counts'])
    terms=[];shares=[];distinct=[];examples=[]
    for task in sorted(tasks):
        early,late=cs=[by[task,w] for w in WINDOWS]
        shares.append(late['specialist_high']/late['high']-early['specialist_high']/early['high'])
        distinct.append(late['distinct_hit']/late['distinct_high']-early['distinct_hit']/early['distinct_high'])
        if all(c['delegations']>0 for c in cs):
            d=[c['delegations']/c['runs'] for c in cs];q=[c['specialist_miss']/c['delegations'] for c in cs]
            more_delegation=sum(q)*(d[1]-d[0])/2
            per_delegation=sum(d)*(q[1]-q[0])/2
            assert abs(more_delegation+per_delegation-(late['specialist_miss']/late['runs']-early['specialist_miss']/early['runs']))<1e-7
            terms.append((more_delegation,per_delegation))
        else:examples.append(task)
    overall={}
    for w in WINDOWS:
        agg=Counter()
        for t in tasks:agg+=by[t,w]
        overall[w+1]=agg
    results=dict(overall=overall,paired_tasks=len(tasks),specialist_high_share_change=confidence(shares),
                 after_repeat_dedup_recall=confidence(distinct),positive_delegations_both_windows=len(terms),
                 extra_misses_per_run_frequency=confidence([a for a,b in terms]),
                 extra_misses_per_run_conditional=confidence([b for a,b in terms]),excluded_tasks=examples)
    (HERE/'delegation_rows.json').write_text(json.dumps(summaries,indent=1)+'\n')
    (HERE/'delegation_results.json').write_text(json.dumps(results,indent=1)+'\n')
    print(json.dumps(results,indent=1))
if __name__=='__main__':
    run()
