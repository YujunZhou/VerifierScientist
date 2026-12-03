"""Derive sharp observable bounds from literal text collisions, then test a frozen text parser."""
import csv
import hashlib
import itertools
import json
from collections import Counter,defaultdict
from pathlib import Path

from parser import read
from records import FIELDS,render,sample,truth,universe
HERE=Path(__file__).resolve().parent
def save(name,obj):
    (HERE/name).write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
def jsonl(name,rows):
    with (HERE/name).open('w') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n')
def evaluate():
    worlds=list(universe());selected=[w for w in worlds if sample(w)]
    assert len(selected)==24 and len(worlds)==80
    notes=[dict(id=w['id'],goal=w['goal'],note=render(w,(1,1,1,1))) for w in selected]
    jsonl('notes.jsonl',notes)
    summary={};records=[];witnesses=[];viewrows=[]
    for mask in itertools.product((0,1),repeat=4):
        title='keep_'+'_'.join(f for f,keep in zip(FIELDS,mask) if keep) if any(mask) else 'keep_none'
        bytext=defaultdict(set);observed=defaultdict(Counter)
        def observable(w):return (w['goal'],render(w,mask))
        for w in worlds:bytext[observable(w)].add(truth(w))
        for w in selected:observed[observable(w)][truth(w)]+=1
        count=Counter(); lengths=[]
        for w in selected:
            view=observable(w); labels=bytext[view];lo,hi=min(labels),max(labels)
            viewrows.append(dict(id=w['id'],mask=title,goal=view[0],note=view[1]))
            p,q,read_bits=read(view[1],w['points']); exact=(p,q)==(lo,hi);point=lo==hi
            count['sharp_points']+=point;count['ambiguous']+=not point;count['exact_parser']+=exact
            count['parser_points']+=p==q;count['covered_actual']+=p<=truth(w)<=q
            count['overwide']+=p<=lo and q>=hi and not exact;count['excludes_compatible']+=p>lo or q<hi
            count['visible_cues']+=sum(mask);count['recognized_cues']+=sum(x is not None for x in read_bits)
            lengths.append(len(view[1]));sample_labels=observed[view]
            records.append(dict(case_id=w['id'],group=w['group'],view=title,actual=truth(w),min=lo,max=hi,
                              parser_min=p,parser_max=q,sample_has_both=len(sample_labels)>1,
                              recognizable=sum(x is not None for x in read_bits),exact=exact))
        count['best_forced_sample_points']=sum(max(freq.values()) for freq in observed.values())
        count['sample_ambiguous_rows']=sum(sum(freq.values()) for freq in observed.values() if len(freq)>1)
        count['distinct_observed_views']=len(observed)
        summary[title]=dict(count,mean_text_chars=sum(lengths)/len(lengths))
        if sum(mask)==3:
            missing=FIELDS[mask.index(0)]
            for key,freq in observed.items():
                if len(freq)<2:continue
                pair=[next(w for w in selected if observable(w)==key and truth(w)==v) for v in sorted(freq)]
                assert observable(pair[0])==observable(pair[1])
                witnesses.append(dict(missing=missing,group=pair[0]['group'],case_ids=[p['id'] for p in pair],
                    same_text_hash=hashlib.sha256(('\n'.join(key)).encode()).hexdigest(),visible=key[1],extrema=sorted(freq)))
    queries=[]
    for w in selected:
        paid=next((i+1 for i,b in enumerate(w['bits']) if b==0),4)
        queries.append(paid)
    save('summary.json',dict(worlds=len(worlds),sample=len(selected),realized_nonzero=sum(truth(w)>0 for w in selected),
         fixed_order=FIELDS,queries_hist=dict(Counter(queries)),mean_queries=sum(queries)/len(queries),views=summary))
    jsonl('paired_views.jsonl',viewrows);jsonl('indistinguishable_examples.jsonl',witnesses)
    with (HERE/'case_results.csv').open('w') as f:
        out=csv.DictWriter(f,fieldnames=records[0]);out.writeheader();out.writerows(records)
    for k,v in summary.items():
        print(k,*[v[col] for col in ('sharp_points','best_forced_sample_points','exact_parser','parser_points','overwide','excludes_compatible','sample_ambiguous_rows','recognized_cues','mean_text_chars')])
    print('query hist',Counter(queries),'mean',sum(queries)/len(queries))
if __name__=='__main__':evaluate()
