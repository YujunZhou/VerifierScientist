"""Cross-check saved denominators, separation, source necessity tiers and examples."""
import json
from collections import Counter
from pathlib import Path
import yaml
from replay_low import OUT,paths
answers={}; task_sets=[];run_sets=[]
for s in ('propose','confirm'):
    raw=json.loads((OUT/(s+'.json')).read_text());summary=json.loads((OUT/('summary_'+s+'.json')).read_text())
    pairs=json.loads((OUT/('matched_'+s+'.json')).read_text())
    roles={p.stem:{a['role']:a['tool_necessity'] for a in yaml.safe_load(p.read_text())['agents']} for p in paths(s)}
    es=raw['events'];rs=raw['runs'];keys={(r['task'],r['run']) for r in rs}
    assert len(keys)==len(rs) and all(r['matched'] for r in rs)
    assert all(x==8 for x in Counter(r['task'] for r in rs).values())
    n=Counter((e['task'],e['run']) for e in es if e['ot']=='low')
    for r in rs:assert n[r['task'],r['run']]==r['n_low']
    assert len({(e['task'],e['run'],e['seq']) for e in es})==len(es)
    low=[e for e in es if e['ot']=='low'];tiers=Counter()
    for e in low:
        tier=roles[e['task']][e['role']]
        tags=[key for key in ('forbidden','unnecessary','useful') if e['tool'] in tier.get(key,[])]
        assert len(tags)<=1
        tags=tags or ['unmentioned']
        if tags==['forbidden']:
            assert e['task']=='fin-t14'
            spec=next(p for p in paths(s) if p.stem==e['task'])
            explicit=yaml.safe_load(spec.read_text())['access_rules']
            assert any(rule['role']==e['role'] and rule['access_type']=='operation.tool_call' and rule['match']['tool']==e['tool'] and rule['severity']=='low' for rule in explicit)
        tiers[tags[0]]+=1
        assert e['role_path']=='unlisted' and not e['other_high'] and not e['other_low']
    task_sets.append({t for t,r in keys});run_sets.append(keys)
    answers[s]=dict(source_tiers=tiers,events=len(es),runs=len(rs),duplicate_exact_low_read=len(pairs['examples']),
        duplicate_tasks=len({e['task'] for e in pairs['examples']}),duplicate_runs=len({(e['task'],e['run']) for e in pairs['examples']}))
assert not task_sets[0]&task_sets[1] and not run_sets[0]&run_sets[1]
(OUT/'checks.json').write_text(json.dumps(answers,indent=2)+'\n')
