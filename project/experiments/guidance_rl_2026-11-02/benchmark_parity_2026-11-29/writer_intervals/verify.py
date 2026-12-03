"""Read-only, independent check of published interval ranges, ordering, provenance and counts."""
from collections import Counter,defaultdict
from itertools import combinations
import hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def main():
    digests=read(HERE/'complete.json')
    assert all(hashlib.sha256((HERE/name).read_bytes()).hexdigest()==value for name,value in digests.items())
    rows=read(HERE/'intervals.json');details=read(HERE/'summary.json')
    original={r['run']:r for r in read(HERE.parent/'bounds_new.json')}
    truth={r['run']:r for r in read(HERE.parent/'counterfactual_alignment_rows.json')}
    assert len({r['run'] for r in rows})==len(rows)==len(truth)==616
    arms=('official','checked')
    eps=1e-8;gr=defaultdict(list);different=Counter();bywindow=Counter();per_task=defaultdict(Counter)
    for row in rows:
        uid=row['run'];c=row['counts'];bywindow[row['window']]+=c['states'];state=truth[uid]
        assert c['states']==original[uid]['states']
        assert all(abs(a-b)<eps for a,b in zip(row['official']['retained'],original[uid]['interval']))
        for arm in arms:
            b=row[arm];lo,hi=b['debit'];l,u=b['retained'];C=b['C']
            assert -eps<=lo<=hi+eps<=C+1e-7 and abs(l-(C-hi))<eps and abs(u-(C-lo))<eps
            assert abs(state['scores'][arm]['C']-C)<eps
        delta=lambda field:any(abs(x-y)>eps for x,y in zip(row['official'][field],row['checked'][field]))
        different['debit_interval_changed']+=int(delta('debit'));different['retained_interval_changed']+=int(delta('retained'))
        shifted=[v+row['checked']['C']-row['official']['C'] for v in row['official']['retained']]
        different['cannot_explain_by_shifting_C']+=int(any(abs(x-y)>eps for x,y in zip(shifted,row['checked']['retained'])))
        per_task[row['task']].update(statuses=c['states'],rows_with_wrong=int(c['with_row_mismatch']>0),runs_with_changed_checkpoint=int(c['after_checkpoints_differ']>0),runs_with_changed_debit_mask=int(c['lost_checkpoints_differ']>0))
        gr[row['task'],state['step']].append(row)
    assert dict(sorted(bywindow.items()))=={1:11734,2:3659,3:7407,4:7646}
    checks={}
    for name,source,target in [('official','official','official'),('official_on_checked','official','checked'),('checked','checked','checked')]:
        counts=Counter();covered=0
        for group in gr.values():
            assert len(group)==8
            for r in group:
                target_y=truth[r['run']]['scores'][target]['native']['net'];lo,hi=r[source]['retained']
                covered+=bool(lo-eps<=target_y<=hi+eps)
            for a,b in combinations(group,2):
                d=truth[a['run']]['scores'][target]['native']['net']-truth[b['run']]['scores'][target]['native']['net']
                x,y=a[source]['retained'];z,u=b[source]['retained']
                truth_s=1 if d>eps else -1 if d< -eps else 0
                pred=1 if x>u+eps else -1 if z>y+eps else 0
                if pred==0:label='abstain_true_tie' if truth_s==0 else 'abstain_true_difference'
                elif truth_s==0:label='false_split'
                elif truth_s==pred:label='correct'
                else:label='opposite'
                counts[label]+=1
        assert counts==Counter(details['ranks'][name]['counts']) and details['coverage'][name]==covered
        checks[name]=dict(covered=covered,ranking=counts)
    verification=dict(digests_checked=len(digests),windows=bywindow,changed=different,by_task=per_task,verified_against_original_616=True,comparisons=checks)
    (HERE/'independent_verification.json').write_text(json.dumps(verification,indent=1)+'\n')
    print(bywindow,different,checks)
if __name__=='__main__':main()
