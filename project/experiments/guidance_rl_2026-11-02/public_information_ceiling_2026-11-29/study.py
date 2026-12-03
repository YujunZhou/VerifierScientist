from collections import Counter,defaultdict
from itertools import combinations,accumulate
from pathlib import Path
from public_views import *
from ceiling import optimum,sign
def tally(c,p,y):
    c['pairs']+=1;c['different']+=y!=0;c['called']+=p!=0;c['correct']+=bool(y and y==p)
    c['wrong_tie']+=p!=0 and y==0;c['reverse']+=bool(p and p==-y)
def key(layers,lev,rid):
    if lev=='nonce':return frozenset([rid])
    return frozenset(x for layer in layers[:LEVELS.index(lev)+1] for x in layer)
def sim(a,b):return len(a&b)/len(a|b) if a or b else 1.
def predict(candidates,k,near):
    if not candidates:return None
    sims=[sim(k,z) for z,v in candidates];best=max(sims)
    if best+1e-8<(.9 if near else 1):return None
    vals=[v for (z,v),s in zip(candidates,sims) if abs(s-best)<1e-8]
    return sum(vals)/len(vals)
def audit(group):
    views=read_local('views_'+group+'.json');book=read_local('book_'+group+'.json')
    ref={r['run']:r for r in json.loads((OLD/('native_'+group+'.json')).read_text())}
    prior={(b['task'],b['step']):b['pred']['original/bound1/2']['pairs'] for b in json.loads((OLD/('book_'+group+'.json')).read_text())}
    by={r['run']:r for r in views};bytask=defaultdict(list)
    for b in book:bytask[b['task']].append(b)
    result={};oracles={}
    for lev in (*LEVELS,'nonce'):
        sums=Counter();examples={};windows=defaultdict(Counter);transfer=defaultdict(Counter);ot={}
        for t,bs in bytask.items():
            ids=[rid for b in bs for rid in b['ids']]
            ks={i:key(by[i]['layers'],lev,i) for i in ids}
            ranks={i:ref[i]['labels']['original']['R'] for i in ids}
            allkeys=Counter(ks.values());sums['runs']+=len(ids);sums['keys']+=len(allkeys);sums['singleton_runs']+=sum(v==1 for v in allkeys.values())
            groups=[]
            for b in bs:
                gids=b['ids'];groups.append([(ks[i],ranks[i]) for i in gids])
                for i,j in combinations(gids,2):
                    l,z=ks[i],ks[j];different=sign(ranks[i]-ranks[j])!=0
                    categories={'exact':l==z,'near':l!=z and sim(l,z)>=.9,'one':len(l^z)==1}
                    cnt=windows[str(b['window'])];cnt['pairs']+=1;cnt['different']+=different
                    for typ,ok in categories.items():
                        if not ok:continue
                        cnt[typ]+=1;cnt[typ+'_different']+=different
                        if different:
                            rank=(by[i]['calls']+by[j]['calls'],max(by[i]['calls'],by[j]['calls']),i,j)
                            if typ not in examples or rank<examples[typ][0]:
                                examples[typ]=[rank,dict(task=t,step=b['step'],ids=[i,j],calls=[by[i]['calls'],by[j]['calls']],labels=[ref[h]['labels']['original'] for h in (i,j)],sizes=[len(l),len(z)],J=sim(l,z),symmetric_difference=sorted(l^z))]
                others=[i for i in ids if i not in gids]
                fold=sorted(gids,key=lambda i:digest('ceiling_split',i))
                for regime,train,test in [('other_window',others,gids),('split',fold[:4],fold[4:]),('split',fold[4:],fold[:4])]:
                    if not train:continue
                    candidates=[(ks[i],ranks[i]) for i in train]
                    for near in (False,True):
                        c=transfer[regime+('_near' if near else '_exact')];pred={i:predict(candidates,ks[i],near) for i in test}
                        c['runs']+=len(test);c['seen_runs']+=sum(v is not None for v in pred.values())
                        for i,j in combinations(test,2):
                            known=pred[i] is not None and pred[j] is not None;c['both_seen']+=known
                            p=sign(pred[i]-pred[j]) if known else 0;tally(c,p,sign(ranks[i]-ranks[j]))
            # Canonicalize un-ordered feature sets into hash-independent integer IDs.
            km={k:h for h,k in enumerate(sorted(allkeys,key=lambda z:tuple(sorted(z))))}
            gs=[[(km[k],r) for k,r in g] for g in groups]
            ot[t]={tag:optimum(gs,ties) for tag,ties in [('direction',False),('all',True)]}
        for c in windows.values():sums.update(c)
        result[lev]={'counts':sums,'windows':windows,'min_examples':{k:v[1] for k,v in examples.items()},'transfer':transfer}
        oracles[lev]={}
        for tag in ['direction','all']:
            agg=Counter()
            for v in ot.values():agg.update(v[tag])
            oracles[lev][tag]=agg
        oracles[lev]['tasks']=ot
    pcs=defaultdict(Counter);pw=defaultdict(lambda:defaultdict(Counter));mechan=Counter()
    for b in book:
        ids=b['ids'];dec=b['blind']|{'prior':prior[b['task'],b['step']]}
        for ix,(i,j) in enumerate(combinations(ids,2)):
            for k in dec:
                arm='rotate' if k.endswith('rot_goal') else 'original';u,v=[ref[h]['labels'][arm] for h in (i,j)]
                y=sign(u['R']-v['R']);p=dec[k][ix]
                for c in [pcs[k],pcs[k+('/equal_C' if abs(u['C']-v['C'])<1e-8 else '/unequal_C')],pw[str(b['window'])][k]]:tally(c,p,y)
            a,z=by[i]['goal'],by[j]['goal'];y=sign(ref[i]['labels']['original']['R']-ref[j]['labels']['original']['R'])
            mid=[(l+h)-(x+w) for (l,h),(x,w) in zip(a,z)]
            state='identical' if a==z else ('tradeoff' if min(mid,default=0)<0<max(mid,default=0) else 'one_sided_or_overlapping')
            mechan[state]+=1;mechan[state+'_different']+=y!=0
    write('audit_'+group+'.json',{'levels':result,'ceilings':oracles,'pareto':pcs,'pareto_windows':pw,'goal_patterns':mechan})
if __name__=='__main__':audit(sys.argv[1])
