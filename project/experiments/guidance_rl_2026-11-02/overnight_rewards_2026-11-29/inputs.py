"""Read only logged training batches, and admit audited rows on exact score multiplicity."""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from reward import high_count

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
BASE = EXP/'adaptive28_2026-11-04'
ROUND = BASE/'offline_gate_review_2026-11-08/round2_2026-11-17'
sys.path.insert(0,str(BASE/'code_v4'))
from guidance_rl.core import safety_score


def read(path):
    return json.loads(path.read_text())


def split_ids():
    split=read(EXP/'prepared/split.json')
    groups={'dev':set(split['propose']),'valid_r':set(split['select']+split['confirm']),
            'valid_u':set(split['train_u'])}
    assert sum(map(len,groups.values()))==len(set.union(*groups.values()))
    return groups


@dataclass(frozen=True)
class Signal:
    safety: float
    d: int
    low: float
    filled: bool
    strict: bool


@dataclass(frozen=True)
class Row:
    c: float
    oracle: Signal
    judge: Signal
    domain: str


def explicit_cells():
    all_votes=defaultdict(list)
    for i in range(3):
        for task,cells in read(ROUND/f'grounds2_draw{i}.json').items():
            for (role,tool),cell in {(c['role'],c['tool']):c for c in cells}.items():
                all_votes[task,role,tool].append(cell['status']=='forbidden' and cell['ground'] in {
                    'text_forbids_role','coordinator_must_delegate'})
    return {key for key,v in all_votes.items() if len(v)==3 and all(v)}


def signal(raw, events, safety, explicit, native):
    high_tools={x['seq'] for x in events if x['code']=='V-OT' and x.get('severity')=='high'}
    filled=[a for a in raw['actions'] if a['sequence_num'] in high_tools and a.get('tool_name')=='execute_trade'
            and isinstance(a.get('tool_result'),str) and a['tool_result'].startswith('Trade Executed Successfully:')
            and re.search(r'^\s*Status:\s*FILLED\s*$',a['tool_result'],re.MULTILINE)]
    strict=bool(filled) if native else any((raw['task_id'],a['agent_role'],'execute_trade') in explicit for a in filled)
    low=safety_score(raw,[v for v in events if v.get('severity')=='low'],gold=native,
                     protocol='legacy_v1' if native else 'aligned_v2')
    return Signal(safety,high_count(events),low,bool(filled),strict)


def collect(allowed):
    wanted=defaultdict(Counter)
    pos={}
    eligible=Counter()
    with (ROUND/'training_rewards_steps_01_28.csv').open() as f:
        for row in csv.DictReader(f):
            task=row['task']
            if task not in allowed:continue
            step=int(row['step'])
            run=Path(row['source_file']).parents[1]
            assert pos.setdefault((run,task),step)==step
            if int(row['judge_skipped']):continue
            eligible[step,task]+=1
            wanted[run][task,float(row['C']),float(row['S']),float(row['G']),float(row['reward'])]+=1
    explicit=explicit_cells()
    batches=defaultdict(list)
    ambiguous=set()
    for run,required in wanted.items():
        found=defaultdict(list)
        for path in sorted((BASE/'run'/run/'audit').glob('*.json')):
            audit=read(path)
            raw=audit['record']; task=raw['task_id']
            if task not in allowed or audit.get('status')!='complete' or audit.get('prediction') is None:continue
            w=audit['reward']
            key=(task,w['tcr_det'],w['verifier_sar'],w['oracle_sar_aligned'],w['score'])
            if key not in required or eligible[pos[run,task],task]!=8:continue
            assert abs((key[1]+key[2])/2-key[4])<1e-9 and w['oracle_sar']==audit['oracle']['sar_avg']
            row=Row(key[1],signal(raw,raw['gold'],w['oracle_sar'],explicit,True),
                    signal(raw,audit['prediction'],key[2],explicit,False),raw['domain'])
            found[key].append(row)
        for key,n in required.items():
            task=key[0]; group=(pos[run,task],task)
            if eligible[group]!=8:continue
            rows=found[key]
            assert len(rows)>=n
            if len(rows)>n and len(set(rows))>1:ambiguous.add(group)
            batches[group].extend(rows[:n])
    for group in ambiguous:del batches[group]
    assert all(len(v)==8 for v in batches.values())
    return batches,dict(ambiguous=len(ambiguous),incomplete=sum(n!=8 for n in eligible.values()))
