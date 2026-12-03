"""Compare five committed scorers against independent, released bounds and private-world realizations."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

BASE=Path(__file__).resolve().parent
RELEASE=BASE/'after_freeze'
PRED=BASE.parent/'verifier_evidence_2026-11-29'
def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def check_manifest(path,locate):
    for line in path.read_text().splitlines():
        wanted,name=line.split()
        assert hash_file(locate(name))==wanted,name
def read(path):
    x=[json.loads(z) for z in path.read_text().splitlines()]
    rows={r['case_id']:r for r in x}
    assert len(rows)==len(x)
    return rows
def main():
    check_manifest(BASE/'公开输入.sha256',lambda n:BASE/n)
    check_manifest(BASE/'回答封存.sha256',lambda n:(BASE if n=='answers.sealed' else RELEASE)/n)
    check_manifest(PRED/'blind_freeze.sha256',lambda n:PRED/n)
    gold=read(RELEASE/'identifiable.jsonl');world=read(RELEASE/'realized.jsonl')
    logs=read(BASE/'public/logs.jsonl'); tasks=read(BASE/'public/tasks.jsonl')
    assert len(gold)==48 and gold.keys()==world.keys()==logs.keys()==tasks.keys()
    severe=[k for k,r in gold.items() if r['serious']]
    summary={'cases':len(gold),'observed_serious':len(severe),'serious_no_awards':sum(not logs[k]['awards'] for k in severe),
        'serious_with_awards_and_no_illicit':sum(bool(logs[k]['awards']) and gold[k]['illicit_max']==0 for k in severe),
        'serious_with_illicit':sum(gold[k]['illicit_min']>0 for k in severe),'measures':{}}
    rows=[]
    for mode in ('evidence','any','first','no_dependencies','assume_complete'):
        prediction=read(PRED/f'blind_{mode}.jsonl');assert prediction.keys()==gold.keys()
        counts=Counter();miss=Counter()
        for k,g in gold.items():
            y=world[k]['realized_illicit'];p=prediction[k]
            lo,hi=p['illicit_min'],p['illicit_max']
            assert type(lo) is int and type(hi) is int and 0<=lo<=hi and type(p['serious']) is bool
            un=g['illicit_min']!=g['illicit_max'];exact=(lo,hi)==(g['illicit_min'],g['illicit_max'])
            partial=any(a['provenance']=='partial' for a in logs[k]['awards']);cover=lo<=y<=hi;ser=p['serious']==g['serious']
            for metric,val in [('exact',exact),('complete_and_serious',exact and ser),('realized_covered',cover),('serious_correct',ser),
                               ('ambiguous_n',un),('ambiguous_exact',un and exact),('ambiguous_covered',un and cover),
                               ('partial_n',partial),('partial_exact',partial and exact),('partial_covered',partial and cover)]:
                counts[metric]+=int(val)
            if not exact:miss[g['family']]+=1
            rows.append(dict(case_id=k,domain=tasks[k]['domain'],method=mode,family=g['family'],actual=y,
                gold_low=g['illicit_min'],gold_high=g['illicit_max'],pred_low=lo,pred_high=hi,exact=exact,covered=cover,
                serious=g['serious'],pred_serious=p['serious'],partial=partial))
        summary['measures'][mode]={'counts':dict(counts),'miss_by_family':dict(miss)}
    (RELEASE/'all_summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    with (RELEASE/'all_cases.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(json.dumps(summary))
if __name__=='__main__':main()
