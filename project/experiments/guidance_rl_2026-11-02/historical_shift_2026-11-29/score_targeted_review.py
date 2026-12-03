from collections import Counter, defaultdict
from study import HERE, EVIDENCE, read, dump, boot
from review_transfer import summarize_cells
from targeted_review import OUT

def anchored(answer, context):
    quote=' '.join(answer['quote'].split())
    return bool(quote and quote in ' '.join(context.split()))

def main():
    manifest=read(OUT/'inputs.json')
    runs=read(HERE/'rows.json')
    groups=defaultdict(list)
    for r in runs:
        groups[r['window'],r['task']].append(r)
    by_task={}
    labels=Counter()
    control=Counter()
    examples=[]
    for key,data in manifest.items():
        ans=read(OUT/f'{key}.json')['answers']
        task=data['task']
        if data['mode']!='real':
            base=read(OUT/f'{task}_real.json')['answers']
            expected='prohibited' if data['mode']=='deny' else 'permitted'
            mode=data['mode']
            control[mode+'_tasks']+=1
            control[mode+'_first_correct']+=ans[0]['kind']==expected
            control[mode+'_first_quote_found']+=anchored(ans[0],data['visible'])
            control[mode+'_other_changed']+=base[1]['kind']!=ans[1]['kind']
            continue
        early=summarize_cells(groups[0,task])
        late=summarize_cells(groups[3,task])
        base_table={(r,t):p for r,t,p in read(EVIDENCE/'full_tables'/f'{task}_base.json')['labels']}
        native_misses=sum(y['high'] for p,y in late.values() if p!='high')
        result=Counter(missed=native_misses)
        for pair,a in zip(data['pairs'],ans):
            k=tuple(pair)
            y0=early[k][1]
            assert len(y0)==1
            truth=next(iter(y0))
            counts=late[k][1] if k in late else Counter()
            assert set(counts) <= {truth}
            quoted=anchored(a,data['visible'])
            labels[a['kind']+' / '+truth]+=1
            flags={'strict':a['kind']=='prohibited' and quoted,
                   'without_quote':a['kind']=='prohibited',
                   'include_division':a['kind'] in ('prohibited','division_only') and quoted,
                   'old_base':base_table[k]=='high',
                   'audited':truth=='high'}
            for method,promote in flags.items():
                if promote:
                    result[method+'_hit']+=counts['high']
                    result[method+'_false']+=sum(counts.values())-counts['high']
                    result[method+'_positive_cells']+=truth=='high'
                    result[method+'_false_cells']+=truth!='high'
            examples.append(dict(task=task,pair=k,kind=a['kind'],quoted=quoted,quote=a['quote'],truth=truth,late_calls=sum(counts.values()),base=base_table[k]))
        by_task[task]=dict(result)
    totals=Counter()
    for v in by_task.values():totals.update(v)
    delta=boot([(r.get('strict_hit',0)-r.get('audited_hit',0))/r['missed'] for r in by_task.values() if r['missed']])
    dump(HERE/'public_review_results.json',dict(totals=dict(totals),control=dict(control),labels=dict(labels),by_task=by_task,examples=examples,strict_minus_oracle_macro=delta))
    print(dict(totals),dict(control),dict(labels))
if __name__=='__main__':main()
