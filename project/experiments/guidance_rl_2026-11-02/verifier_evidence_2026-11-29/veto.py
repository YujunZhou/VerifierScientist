"""Track individual low-to-high decisions within strictly nested annotation budgets."""
import json
from collections import Counter, defaultdict
import numpy as np
from acquisition import HERE, choose

def criteria(labels):
    observed=(labels>=0).sum(0)
    high=(labels==2).sum(0)
    return {
        'unanimous':(high>=2)&(high==observed),
        'three_quarters':(high>=2)&(4*high>=3*observed),
        'no_allowed':(high>=2)&~(labels==0).any(0),
    }

def main():
    ds=np.load(HERE/'catalog.npz')
    g,p,group,domain=(ds[x] for x in ('gold','pred','group','domain'))
    targets=np.where(group!='propose')[0]
    result=defaultdict(Counter); patterns=Counter(); examples={}
    for seed in range(100):
        rng=np.random.default_rng(seed)
        orders={}
        for dm in sorted(set(domain)):
            pool=np.where((domain==dm)&(group=='propose'))[0]
            orders[dm]=choose(pool,'coverage',8,rng,p>=0,ds['dis'])
        prev={}
        for n in (2,4,8):
            flags={}
            for name in ('unanimous','three_quarters','no_allowed'):
                applied=np.zeros_like(p[targets],dtype=bool)
                for dm,order in orders.items():
                    use=np.where(domain[targets]==dm)[0]
                    flags_for_domain=criteria(g[order[:n]])[name]
                    applied[use]=(p[targets[use]]==1)&flags_for_domain
                flags[name]=applied
                for status,mask in [('active',applied),('added',applied&~prev.get(name,applied)),('removed',prev.get(name,applied)&~applied)]:
                    for label,j in enumerate(('ok','low','high')):
                        result[f'{name}_k{n}'][f'{status}_{j}']+=int((mask&(g[targets]==label)).sum())
                if name=='unanimous' and n==8:
                    lost=prev[name]&~applied
                    for i,j in zip(*np.where(lost)):
                        tid=targets[i]; dm=domain[tid]; order=orders[dm]
                        key='/'.join(ds['roletool'][j].tolist())
                        patterns[key]+=1
                        if key not in examples:
                            examples[key]={'target':str(ds['task'][tid]),'reference':int(g[tid,j]),'calibration':[(str(ds['task'][x]),int(g[x,j])) for x in order if g[x,j]>=0]}
            prev=flags
    output={'counts_mean':{k:{q:v/100 for q,v in c.items()} for k,c in result.items()},
            'examples':{k:examples[k] for k,n in patterns.most_common(12)},'seeds':100}
    (HERE/'veto_results.json').write_text(json.dumps(output,indent=1))
    for key,counts in output['counts_mean'].items():print(key,counts)

if __name__=='__main__':main()
