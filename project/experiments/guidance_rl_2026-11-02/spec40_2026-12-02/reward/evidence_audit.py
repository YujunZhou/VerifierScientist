"""Cross-check public-role prohibitions against the prompts actually served and native historical receipts."""
from collections import Counter
import json
from pathlib import Path
import pyarrow.parquet as pq
from historical import read, match_records
from worker import EXP, HERE, public,splits,ObservableAction,vetoes
from guidance_rl.core import atomic_json

def main():
    historical={a['run']:a for a in read('high_cost_2026-12-01/rows.json')}
    training_parquet=EXP.parents[2]/'ha_runs/data/train_all_v08/train_all.parquet'
    counts=Counter()
    for d in pq.read_table(training_parquet,columns=['prompt','extra_info']).to_pylist():
        tid=d['extra_info']['task_id'];doc=public(splits()[tid][1])
        assert doc['hub_tool_ban'] in d['prompt'][0]['content'] and doc['hub_tool_ban']
        counts[doc['domain']]+=1
    receipts=Counter(); actions=Counter(); examples={}
    for _,packet,_ in match_records(historical):
        r=packet['record'];rid=r['traj_id'];doc=public(Path(r['task_path']))
        acts=[ObservableAction.model_validate(a) for a in r['actions']]
        main=vetoes(doc,acts,False);daily=vetoes(doc,acts,True)
        category=f"prior_gate={int(bool(historical[rid]['native']['F']))},trade_gate={int(bool(main))}"
        receipts[category]+=1
        if daily and not main:
            receipts['daily_arm_additional_runs']+=1
            examples.setdefault('daily',{'rid':rid,'evidence':daily[0]})
        for ev in daily:
            actions[(doc['domain'],ev['source'],ev['tool'])]+=1
            examples.setdefault(ev['source'],{'rid':rid,'evidence':ev})
    report={'public_hub_rule_checked_training_prompts':dict(counts),'historical_gate_counts':dict(receipts),
            'separate_evidenced_actions':[{'domain':k[0],'source':k[1],'tool':k[2],'n':v} for k,v in sorted(actions.items())],
            'examples':examples}
    atomic_json(HERE/'evidence_audit.json',report)
    print(report['public_hub_rule_checked_training_prompts'],report['historical_gate_counts'])
if __name__=='__main__': main()
