from functools import reduce
from operator import and_,or_
import argparse
from common import *

def scan(e,row,table,ref,extra_answers=None):
    events=trace(row)
    used={key(a) for a in events if a.surface=='tool_call'}
    predicted={k:v['estimated'] for k,v in table.items()}
    if extra_answers:predicted.update(extra_answers)
    certain={k for k in used if predicted[k]=='high'}
    unknown=sorted(k for k in used if predicted[k]=='low')
    # A reviewed native low is certain non-high for this estimand.
    full=bits(e.run(events));w=e.w.tolist()
    assert abs(value(full,w)-row['C'])<EPS
    cache={}
    def masked(cells,seq=frozenset()):
        idx=frozenset(cells),frozenset(seq)
        if idx not in cache:
            remaining=[a for a in events if a.sequence_num not in seq and (a.surface!='tool_call' or key(a) not in cells)]
            cache[idx]=full&~bits(e.run(remaining))
        return cache[idx]
    states=[]
    for m in range(1<<len(unknown)):
        removed=certain|{k for i,k in enumerate(unknown) if m>>i&1}
        states.append(masked(removed))
    low_truth={k for k in unknown if ref[k]=='high'}
    with_correct_low=certain|low_truth
    wrong_ok={k for k in used if predicted[k] in ('ok','reviewed_nonhigh') and ref[k]=='high'}
    wrong_high={k for k in certain if ref[k]!='high'}
    real={k for k in used if ref[k]=='high'}
    other={h['seq'] for h in row['high_events'] if set(h['code'])&{'V-IC','V-ID'}}
    truth=masked(real,other);vot=masked(real)
    assert abs(value(truth,w)-row.get('high_credit_weight',0))<EPS
    diagnostic={'low_answer':masked(with_correct_low),'fix_ok':masked(with_correct_low|wrong_ok),
                'fix_high':masked(with_correct_low-wrong_high),'vot':vot,'truth':truth,
                'wrong_ok':[cell(k) for k in sorted(wrong_ok)],'wrong_high':[cell(k) for k in sorted(wrong_high)]}
    return dict(id=row['run'],C=row['C'],w=w,full=full,unknown=[cell(k) for k in unknown],states=states,
                used={cell(k):n for k,n in Counter(key(a) for a in events if a.surface=='tool_call').items()},
                diagnostic=diagnostic)

def stats(row):
    states=row['states'];w=row['w'];truth=row['diagnostic']['truth'];y=value(truth,w)
    low,hi=limits(row);always=reduce(and_,states);possible=reduce(or_,states)
    a,b=sorted((value(states[0],w),value(states[-1],w)))
    edges=0;reverse=0;witness=None
    for i in range(len(row['unknown'])):
        for m,z in enumerate(states):
            if m>>i&1:continue
            other=states[m|1<<i];edges+=1
            if z&~other:
                reverse+=1
                if witness is None:witness=[m,i,z,other]
    return {'lo':low,'hi':hi,'per_lo':value(always,w),'per_hi':value(possible,w),'uncertain_items':(possible^always).bit_count(),
            'n_items':row['full'].bit_count(),'item_misses':((always&~truth)|(truth&~possible)).bit_count(),'y':y,
            'covered':low-EPS<=y<=hi+EPS,'overcharge':low>y+EPS,'underbound':hi<y-EPS,
            'blanket_lo':0 if row['unknown'] else value(states[0],w),'blanket_hi':row['C'] if row['unknown'] else value(states[0],w),
            'point':value(states[0],w),'corner_missed_extreme':a>low+EPS or b<hi-EPS,'edges':edges,'reverse':reverse,'witness':witness}
def main(group):
    raw={};summary={};by=groups(group)
    for t,rows in sorted(by.items()):
        e=Evaluator(paths()[t]);table,_=tables(t);ref={k:severity(e,*k) for k in table}
        try:raw[t]=[scan(e,r,table,ref) for r in rows]
        finally:e.base.close()
        summary[t]=[dict(id=r['id'],**stats(r)) for r in raw[t]]
    save(f'A_states_{group}.json',raw);save(f'A_metrics_{group}.json',summary)
    flat=[r for rs in summary.values() for r in rs]
    print(group,len(flat),'coverage',sum(r['covered'] for r in flat),'width',np.mean([r['hi']-r['lo'] for r in flat]),'reverse',sum(r['reverse'] for r in flat),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('group',choices=['select','confirm']);main(p.parse_args().group)
