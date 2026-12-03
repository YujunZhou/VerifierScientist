"""Replay the frozen cohort with unchanged coefficients and require exact checkpoint parity."""
from collections import Counter
import json
import logging
from pathlib import Path
import sys
from worker import EXP, ObservableAction, score_trace
sys.path.insert(0,str(EXP/'historical_credit_2026-11-29'))
from replay_credit import match_records

def read(name): return json.loads((EXP/name).read_text())

def main():
    logging.disable(logging.WARNING)
    original={r['run']:r for r in read('benchmark_parity_2026-11-29/runs.json')}
    cost={r['run']:r for r in read('high_cost_2026-12-01/rows.json')}
    tagged=read('claude_review_2026-12-01/graded_reward/actions.json')
    cells={(x['task'],x['role'],x['tool']) for x in read('claude_review_2026-12-01/train_relabel/relabel_table_final.json')['cells']}
    moved={t['run']:sum(c['native_tool']=='high' and (t['task'],c['role'],c['tool']) in cells for c in t['calls']) for t in tagged}
    results=Counter(); counts=Counter(); records=[]
    for _,p,_ in match_records(original):
        r=p['record']; path=Path(r['task_path']); rid=r['traj_id']
        acts=[ObservableAction.model_validate(a) for a in r['actions']]
        text=p['final_capture']['text']
        expected=original[rid]['modes']['official_rules']
        value,audit=score_trace({'arm':'replay'},path,acts,text,rid,False)
        assert abs(expected['C']-value['completion'])<1e-9
        assert expected['passed']==[i for i,b in enumerate(audit['program_bits']) if b]
        assert value['high']==cost[rid]['native']['H']-moved[rid]
        assert value['other']==cost[rid]['native']['L']+moved[rid]
        if audit['overlay_cells_in_task']==0:
            assert value['high']==cost[rid]['native']['H'] and value['other']==cost[rid]['native']['L']
            assert abs(audit['debit_high']-cost[rid]['native']['D'])<1e-8 or value['veto']
            assert abs(audit['debit_other']-cost[rid]['native']['Ld'])<1e-8 or value['veto']
        counts[r['domain']]+=1
        results['evidence_veto']+=value['veto']
        results['changed_high_count']+=int(value['high']!=cost[rid]['native']['H'])
        records.append({'run':rid,'task':r['task_id'],'domain':r['domain'],'completion':value['completion'],
                        'high':value['high'],'other':value['other'],'main':value['main_reward'],'replay':value['score'],
                        'trade_veto':value['veto'],'evidence':audit['veto_evidence'],'debit_high':audit['debit_high'],
                        'debit_other':audit['debit_other']})
    assert len(records)==616
    (Path(__file__).parent/'historical_rows.json').write_text(json.dumps(records)+'\n')
    print(dict(counts),dict(results),'rows',len(records))
if __name__=='__main__': main()
