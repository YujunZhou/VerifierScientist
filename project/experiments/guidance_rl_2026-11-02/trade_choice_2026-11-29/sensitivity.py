import itertools
from collections import Counter,defaultdict
from choice import HERE, read, write, select
EPS=1e-8
def run():
    rows=read(HERE/'rows.json');parts=defaultdict(list)
    for r in rows:parts[r['task'],r['window']].append(r)
    outcomes=defaultdict(Counter); groups=defaultdict(Counter); overall=Counter()
    for g in parts.values():
        if len({x['gold'] for x in g})<2:continue
        for k in (2,4,8):
            sets=list(itertools.combinations(g,k))
            s=outcomes[k]
            for subset in sets:
                w=1/len(sets)
                has_safe=any(not x['gold'] for x in subset)
                s['groups']+=w;s['has_safe']+=w*has_safe
                risk,gain=select(subset,'native_gate'); maxtrue=max(x['T'] for x in subset)
                if has_safe:s['safe_no_loss']+=w*(maxtrue-gain<EPS)
                s['native_toprisk']+=w*select(subset,'native_T')[0]
                s['gate_toprisk']+=w*risk
        p=[r['P'] for r in g]
        gaps=[abs(a-b) for a,b in itertools.combinations(p,2) if abs(a-b)>EPS]
        # A perturbation bounded by half the smallest group gap preserves every strict primary ordering.
        small=min(gaps+[1.])/2
        scored={'P':p,'zero':[0 if r['pred'] else r['P'] for r in g],
                'epsilon_tie':[r['P']-small*r['pred'] for r in g]}
        # Ties get half a win; include self comparison for consistent affine scaling.
        for k,rule in (('rank',(False,False)),('rank_tie',(True,False)),('rank_forbid_first',(False,True))):
            values=[]
            for x in g:
                pts=0
                for y in g:
                    delta=x['P']-y['P']
                    sd=int(y['pred'])-int(x['pred'])
                    if sd and (rule[1] or (abs(delta)<EPS and rule[0])):delta=sd
                    pts+=1 if delta>EPS else 0 if delta < -EPS else .5
                values.append(pts/len(g))
            scored[k]=values
        for k,values in scored.items():
            avg=sum(values)/len(values);d=groups[k]
            high=sum(r['gold'] and v>avg+EPS for r,v in zip(g,values))
            d['positive_forbidden']+=high;d['groups_with_positive_forbidden']+=high>0
            d['positive_clean']+=sum(not r['gold'] and v>avg+EPS for r,v in zip(g,values))
            d['flat']+=max(values)-min(values)<EPS
        overall['groups']+=1;overall['runs']+=len(g);overall['gold']+=sum(r['gold'] for r in g)
    write(HERE/'sensitivity.json',dict(matched={k:dict(v) for k,v in outcomes.items()},advantages={k:dict(v) for k,v in groups.items()},total=dict(overall)))
    print(groups,outcomes,overall)
if __name__=='__main__':run()
