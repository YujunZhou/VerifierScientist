from collections import Counter,defaultdict
from itertools import combinations
import numpy as np
from io_local import *
from directions import sign,CANDIDATES,control
def tally(c,p,y,tag):
    c[tag+'_n']+=1;c[tag+'_different']+=y!=0;c[tag+'_called']+=p!=0
    c[tag+'_correct']+=p!=0 and p==y;c[tag+'_reversed']+=p!=0 and p==-y
    c[tag+'_false_tiebreak']+=p!=0 and y==0
def metrics(dec,C,R):
    c=Counter(groups=1)
    for p,(i,j) in zip(dec['pairs'],combinations(range(len(R)),2)):
        y=sign(R[i]-R[j]);tally(c,p,y,'pair')
        tally(c,p,y,'same_C' if abs(C[i]-C[j])<1e-8 else 'diff_C')
    mean=sum(R)/len(R)
    for p,v in zip(dec['adv'],R):
        y=sign(v-mean);tally(c,p,y,'adv')
        if y:c['adv_pos' if y==1 else 'adv_neg']+=1
        if p==y and y:c['hit_pos' if y==1 else 'hit_neg']+=1
        if p:c['called_pos' if p==1 else 'called_neg']+=1
    c['gold_nonflat']=max(R)-min(R)>1e-8
    c['both_correct']=bool(c['hit_pos'] and c['hit_neg'])
    return c
def ratio(c,a,b):return c[a]/c[b] if c[b] else None
def aggregate(group):
    native={r['run']:r for r in read(HERE/f'native_{group}.json')}
    book=read(HERE/f'book_{group}.json')
    summary=defaultdict(Counter)
    for b in book:
        if not all(i in native for i in b['ids']):continue
        gold=[native[i]['labels']['original'] for i in b['ids']];C=[x['C'] for x in gold];R=[x['R'] for x in gold]
        for name,pred in b['pred'].items():
            if name.startswith('original/'):summary[name.removeprefix('original/')].update(metrics(pred,C,R))
    return summary
def choose():
    summary=aggregate('select')
    stats={}
    for k,c in summary.items():
        pr=ratio(c,'pair_correct','pair_called') or 0
        cv=ratio(c,'pair_called','pair_n') or 0;pos=ratio(c,'hit_pos','adv_pos') or 0;neg=ratio(c,'hit_neg','adv_neg') or 0
        stats[k]={'counts':dict(c),'precision':pr,'coverage':cv,'positive_recall':pos,'negative_recall':neg,
                  'passes':cv>=.15 and pr>=.80 and min(pos,neg)>=.10}
    order=[f'{name}/{m}' for name,m in CANDIDATES]
    valid=[k for k in order if stats[k]['passes']]
    if valid:key=max(valid,key=lambda k:(stats[k]['counts']['pair_correct'],stats[k]['precision']))
    else:
        enough=[k for k in order if stats[k]['coverage']>=.15]
        key=max(enough,key=lambda k:stats[k]['precision']) if enough else 'intent1/1'
    save('chosen.json',{'method':key,'qualified':bool(valid),'select':stats,'select_book_sha':hashfile(HERE/'book_select.json')})
    print('selection',key,stats[key])
def limit_to_quota(values,reference,ids):
    result={}
    for dim in ['pairs','adv']:
        v=[a-b for a,b in combinations(values,2)] if dim=='pairs' else [a-np.mean(values) for a in values]
        wanted=sum(p!=0 for p in reference[dim])
        ranked=sorted(range(len(v)),key=lambda i:(-round(abs(v[i]),9),digest('quota',tuple(ids),dim,i)))
        mask=set(ranked[:wanted])
        result[dim]=[sign(x) if i in mask else 0 for i,x in enumerate(v)]
    return result
def eval_group(item,projections,native,chosen):
    ids=item['ids'];C=[native[i]['labels']['original']['C'] for i in ids]
    R=[native[i]['labels']['original']['R'] for i in ids]
    altC=[native[i]['labels']['rotate']['C'] for i in ids];altR=[native[i]['labels']['rotate']['R'] for i in ids]
    target=item['pred']['original/'+chosen]
    decs={'public':target,'role_blind':item['pred']['blind/'+chosen],'abstain':item['pred']['abstain']}
    controls={'C':C,**{k:[projections[i][k] for i in ids] for k in ('old','count','breadth','length')}}
    for k,values in controls.items():
        pred=control(values);decs[k]=pred;decs[k+'_quota']=limit_to_quota(values,target,ids)
        decs[k+'_mask']={dim:[p if flag else 0 for p,flag in zip(pred[dim],target[dim])] for dim in pred}
    stats={k:metrics(p,C,R) for k,p in decs.items()}
    for k,p in [('rotated',item['pred']['rotate/'+chosen]),('static_on_rotated',target),
                ('blind_on_rotated',item['pred']['blind/'+chosen])]:stats[k]=metrics(p,altC,altR)
    c=Counter()
    for dim in ['pairs','adv']:
        actual=control(R)[dim];switched=control(altR)[dim];pred=target[dim];new=item['pred']['rotate/'+chosen][dim]
        for y,z,x,v in zip(actual,switched,pred,new):
            c[dim+'_n']+=1;c[dim+'_native_changed']+=y!=z;c[dim+'_pred_changed']+=x!=v
            if y!=z:
                c[dim+'_change_with_correct_after']+=x!=v and v==z and v!=0
                c[dim+'_exact_transition']+=x==y and v==z
    stats['role_transitions']=c
    return stats
def report(group):
    chosen=read(HERE/'chosen.json')['method']
    p={r['run']:r for r in read(HERE/f'public_{group}.json')};n={r['run']:r for r in read(HERE/f'native_{group}.json')}
    tasks={};windows=defaultdict(lambda:defaultdict(Counter));all_=defaultdict(Counter);missing=[]
    for b in read(HERE/f'book_{group}.json'):
        if not all(i in n for i in b['ids']):missing.append([b['task'],b['step']]);continue
        stats=eval_group(b,p,n,chosen)
        tasks[b['task']+'/'+str(b['step'])]=stats
        for k,c in stats.items():windows[str(b['window'])][k].update(c);all_[k].update(c)
    save(f'results_{group}.json',{'method':chosen,'windows':windows,'total':all_,'task_step':tasks,'missing_groups':missing})
    print(group,[(w,v['public']['pair_correct'],v['public']['pair_called'],v['public']['pair_different']) for w,v in windows.items()])
if __name__=='__main__':
    if sys.argv[1]=='choose':choose()
    else:report(sys.argv[1])
