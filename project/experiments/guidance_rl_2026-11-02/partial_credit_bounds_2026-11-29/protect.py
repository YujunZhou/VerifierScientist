import argparse
from B_review import available
from A_bounds import scan
from C_rank import group_scores
from common import *
def main(group):
    orig=read(f'A_states_{group}.json');plans=read(f'B_plans_{group}.json')
    b=read(f'B_states_{group}.json');blank=read(f'A_metrics_{group}.json')
    output=defaultdict(Counter);records=[];per={}
    for t,rs in groups(group).items():
        src={r['id']:r for r in orig[t]};tab,_=tables(t);e=Evaluator(paths()[t]);per[t]={}
        try:
            ref={k:severity(e,*k) for k in tab}
            for fold,p in enumerate(plans[t]):
                train=set().union(*(set(src[k]['used']) for k in p['train']))
                for method in ['none','width2']:
                    bundle=[];asked=p['selected'].get(method,[])
                    by_id={r['id']:r for r in b[t] if r['method']==method}
                    for r in rs:
                        rid=r['run']
                        if rid not in p['test']:continue
                        old=by_id[rid];current=dict(old)
                        unknown=[tuple(k.split('/')) for k in src[rid]['used'] if k not in train and k not in src[rid]['unknown'] and available(tab[tuple(k.split('/'))])]
                        if unknown:
                            overrides={k:'low' for k in unknown}
                            for k in asked:
                                pair=tuple(k.split('/'));overrides[pair]='high' if ref[pair]=='high' else 'reviewed_nonhigh'
                            new=scan(e,r,tab,ref,overrides)
                            current.update(states=new['states'],unknown=new['unknown'])
                        l,h=limits(current);y=current['y']
                        assert l<=old['lo']+EPS and h>=old['hi']-EPS
                        output[method].update(n=1,guarded=bool(unknown),wider=h-l>old['hi']-old['lo']+EPS,covered=l-EPS<=y<=h+EPS,
                                              over=l>y+EPS,wide=h>l+EPS,width=h-l)
                        records.append({'task':t,'id':rid,'fold':fold,'method':method,'lo':l,'hi':h,'y':y,'extra':len(unknown)})
                        bundle.append(current)
                    metrics,errors,examples=group_scores(bundle,{v['id']:v for v in blank[t]})
                    output[method].update(metrics['joint']);per[t][str((fold,method))]=metrics['joint']
        finally:e.base.close()
    save(f'guard_{group}.json',{'total':output,'runs':records,'per_task':per})
    for k,c in output.items():print(group,k,c['covered'],c['n'],c['width']/c['n'],c['pair_correct'],c['pair_direction'],c['adv_correct'],c['adv_direction'])
if __name__=='__main__':
    from collections import defaultdict
    p=argparse.ArgumentParser();p.add_argument('group',choices=['select','confirm']);main(p.parse_args().group)
