from collections import Counter,defaultdict
from itertools import combinations
from common import *
def sign(z):return int(z>EPS)-int(z< -EPS)
def certificate(lo,hi):
    if lo>EPS:return 1
    if hi< -EPS:return -1
    if abs(lo)<EPS and abs(hi)<EPS:return 0
    return None
def put(c,kind,pred,target):
    c[kind+'_n']+=1;c[kind+'_nonnull']+=target!=0
    if pred is None:c[kind+'_abstain']+=1;return
    if pred==0:
        c[kind+'_cert_tie']+=1;c[kind+'_false_tie']+=target!=0;return
    c[kind+'_direction']+=1
    c[kind+'_correct']+=pred==target;c[kind+'_reversed']+=pred==-target;c[kind+'_false_on_tie']+=target==0

def group_scores(rows,blanket):
    glob=sorted({k for r in rows for k in r['unknown']})
    masks=np.arange(1<<len(glob))
    vals=[];support=[]
    for r in rows:
        active=set()
        loc=np.zeros_like(masks)
        for i,k in enumerate(r['unknown']):loc|=((masks>>glob.index(k))&1)<<i
        rewards=np.array([r['C']-value(z,r['w']) for z in r['states']])
        vals.append(rewards[loc])
        for i,k in enumerate(r['unknown']):
            if np.any(abs(rewards-rewards[np.arange(len(rewards))^(1<<i)])>EPS):active.add(k)
        support.append(active)
    vals=np.asarray(vals);n=len(rows);oracle=np.array([r['C']-r['y'] for r in rows])
    lo=vals.min(1);hi=vals.max(1)
    blo=np.array([r['C']-blanket[r['id']]['blanket_hi'] for r in rows]);bhi=np.array([r['C']-blanket[r['id']]['blanket_lo'] for r in rows])
    intervals={'independent':(lo,hi),'blanket':(blo,bhi)}
    result=defaultdict(Counter);errors=[];examples=[]
    for i,j in combinations(range(n),2):
        difference=vals[i]-vals[j];target=sign(oracle[i]-oracle[j])
        states={k:certificate(l[i]-h[j],h[i]-l[j]) for k,(l,h) in intervals.items()}
        states.update(joint=certificate(difference.min(),difference.max()),mid=sign(lo[i]+hi[i]-lo[j]-hi[j]),raw_C=sign(rows[i]['C']-rows[j]['C']))
        for k,p in states.items():
            c=result[k];put(c,'pair',p,target)
            if abs(rows[i]['C']-rows[j]['C'])<EPS:put(c,'same_C',p,target)
            c['oracle_margin']+=abs(oracle[i]-oracle[j])
            if p==target and p in [-1,1]:c['margin_retained']+=abs(oracle[i]-oracle[j])
        q=result['joint']
        q['shared_keys_pairs']+=bool(set(rows[i]['unknown'])&set(rows[j]['unknown']))
        q['shared_effects_pairs']+=bool(support[i]&support[j])
        q['shared_added_dir']+=states['joint'] in (-1,1) and states['independent'] is None
        if states['joint'] is not None and states['joint']!=target:
            errors.append({'ids':[rows[i]['id'],rows[j]['id']],'gold_diff':oracle[i]-oracle[j],'estimated_diff':[float(difference.min()),float(difference.max())]})
        if states['independent'] is None and states['joint'] is not None and len(examples)<2:
            examples.append({'ids':[rows[i]['id'],rows[j]['id']],'joint':states['joint'],'difference':[float(difference.min()),float(difference.max())]})
    centered=vals-vals.mean(0)
    decisions=defaultdict(list)
    for i in range(n):
        target=sign(oracle[i]-oracle.mean());dec={}
        for k,(l,h) in intervals.items():
            others=np.arange(n)!=i
            dec[k]=certificate(((n-1)*l[i]-h[others].sum())/n,((n-1)*h[i]-l[others].sum())/n)
        mid=(lo+hi)/2;C=np.asarray([r['C'] for r in rows])
        dec.update(joint=certificate(centered[i].min(),centered[i].max()),mid=sign(mid[i]-mid.mean()),raw_C=sign(C[i]-C.mean()))
        for k,p in dec.items():
            put(result[k],'adv',p,target);decisions[k].append(p if p==target else None)
    for k,ds in decisions.items():
        result[k]['groups']+=1
        result[k]['gold_nonflat_groups']+=np.ptp(oracle)>EPS
        result[k]['correct_both_sign_groups']+=1 in ds and -1 in ds
    return {k:{j:float(v) for j,v in x.items()} for k,x in result.items()},errors,examples

def aggregate(group):
    b=read(f'B_states_{group}.json');a=read(f'A_metrics_{group}.json')
    tasks={};errors=[];examples=[]
    for t,rs in b.items():
        blanket={r['id']:r for r in a[t]};sets=defaultdict(list)
        for r in rs:
            sets[r['method'],r['fold']].append(r)
            if r['method']=='none':sets['eight',0].append(r)
        per=defaultdict(Counter)
        for (name,fold),rows in sets.items():
            result,err,ex=group_scores(rows,blanket)
            for method,c in result.items():
                if method=='blanket' and name not in ('none','eight'):continue
                per[name+'/'+method].update(c)
            if err:errors.append({'task':t,'method':name,'fold':fold,'errors':err})
            if ex:examples.append({'task':t,'method':name,'examples':ex})
        tasks[t]=per
    total={k:sum((v[k] for v in tasks.values()),Counter()) for k in next(iter(tasks.values()))}
    # Ratio of total correct directions over total native non-ties, resampling paired tasks.
    index=np.random.default_rng(1032).integers(len(tasks),size=(5000,len(tasks)));intervals={}
    for x,y in [('eight/joint','eight/independent'),('eight/joint','eight/blanket'),('width2/joint','none/joint'),('width2/joint','frequency2/joint')]:
        for kind in ('pair','adv','same_C'):
            arr=np.array([[v[x][kind+'_correct']-v[y][kind+'_correct'],v[x][kind+'_nonnull']] for v in tasks.values()])
            sample=arr[index].sum(1);nz=sample[:,1]>0
            if nz.any():
                bounds=np.quantile(sample[nz,0]/sample[nz,1],[.025,.975])
                intervals[x+'-'+y+'/'+kind]=[float(arr[:,0].sum()/arr[:,1].sum()),*bounds.tolist()]
    save(f'C_results_{group}.json',{'total':total,'per_task':tasks,'differences':intervals,'exceptions':errors,'shared_examples':examples})
    print(group,{k:{a:int(v.get(a,0)) for a in ('pair_n','pair_nonnull','pair_direction','pair_correct','adv_nonnull','adv_correct')} for k,v in total.items() if k in ('eight/joint','none/joint','width2/joint')})
if __name__=='__main__':
    import sys
    aggregate(sys.argv[1])
