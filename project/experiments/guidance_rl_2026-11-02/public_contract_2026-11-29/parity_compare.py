"""Rescore saved predictions only; retain legacy reproduction and all original groups."""
import json,sys
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
from contract import ROOT,OLD,read,save
from directions import control,directions,sign
INFO=OLD.parent/'public_information_ceiling_2026-11-29'
sys.path.insert(0,str(INFO))
from ceiling import optimum
def get(p):return json.loads(p.read_text())
def status_dir(a,b):
    neg={'contradicted','unobserved'}
    return int(a=='verified' and b in neg)-int(b=='verified' and a in neg)
def pair_counts(c,p,y):
    c['pairs']+=1;c['different']+=y!=0;c['called']+=p!=0;c['correct']+=p!=0 and p==y;c['reverse']+=p!=0 and y==-p;c['false_split']+=p!=0 and y==0
def bound(c,lo,hi,v):
    c['runs']+=1;c['low_miss']+=v<lo-1e-8;c['high_miss']+=v>hi+1e-8;c['covered']+=lo-1e-8<=v<=hi+1e-8
def main():
    records=get(OLD.parent/'benchmark_parity_2026-11-29'/'runs.json');rows={r['run']:r for r in records}
    metrics=read('metrics_confirm.json')
    old_bounds={r['run']:(r['lo'],r['hi']) for r in metrics['bounds']}
    public={r['run']:r for r in metrics['rows']}
    old_native={r['run']:r['labels']['original'] for r in get(OLD/'native_confirm.json')}
    revised={r['run']:r['result'] for r in read('revised_public_confirm.json')}
    final=read('final_public_confirm.json');owned=read('parity_ownership.json')['states']
    contracts=read('revised_contracts_confirm.json');winner=read('selection.json')['winner']
    primary=read('contracts_confirm.json');pubrows={r['run']:r for r in read('public_confirm.json')}
    views={r['run']:r for r in get(INFO/'views_confirm.json')};info={(r['task'],r['step']):r for r in get(INFO/'book_confirm.json')}
    books=get(OLD/'book_confirm.json')
    assert len(rows)==len(records)==616
    assert all(set(x)==set(rows) for x in (old_bounds,public,old_native,revised,final,owned,views,pubrows))
    modes=('training','official_rules');task_stats={};summary={};intervals={};witness={};changes=Counter()
    for name in modes:
        signs=defaultdict(Counter);windows=defaultdict(lambda:defaultdict(Counter));layers=defaultdict(lambda:defaultdict(Counter));ranges=defaultdict(Counter)
        accuracy=defaultdict(Counter);adv=Counter();groups=defaultdict(list);collide=Counter()
        for rid,r in rows.items():
            old=r['modes']['training'];cur=r['modes'][name];T=cur['C']-cur['native']['D'];gold=old_native[rid]
            assert abs(old['C']-gold['C'])<1e-8 and abs(old['native']['D']-gold['D'])<1e-8
            if name=='official_rules':
                changes['C_up']+=cur['C']>old['C']+1e-8;changes['D_changed']+=abs(cur['native']['D']-old['native']['D'])>1e-8
                changes['T_changed']+=abs(T-(old['C']-old['native']['D']))>1e-8
            truth=owned[rid]['old' if name=='training' else 'new']
            for k,pos in [('initial',public[rid]['status']=='verified'),('revised',revised[rid]['status']=='verified'),('final',final[rid]['status']=='verified')]:
                c=accuracy[k];c['all']+=1;c['matches']+=truth;c['affirm']+=pos;c['correct_affirm']+=pos and truth
            n=contracts[r['task']]['numbered_steps']
            for k,(lo,hi) in [('frozen_equal_share',old_bounds[rid]),('revised_equal_share',revised[rid]['bound_stress']),
                ('true_scope_equal_share',((1/n,1.) if truth else (0.,1-1/n)) if n else (0.,1.)),('published',(0.,1.))]:bound(ranges[k],lo,hi,T)
        for b in books:
            t=b['task'];s=b['step'];ids=b['ids'];w=b['window'];aux=info[t,s];assert ids==aux['ids']
            assert all((rows[i]['task'],rows[i]['step'],rows[i]['window'])==(t,s,w) for i in ids)
            native=[rows[i]['modes'][name] for i in ids];C=[m['C'] for m in native];T=[m['C']-m['native']['D'] for m in native]
            blind=b['pred'];order=blind['original/bound1/2']
            options={'public_order':order['pairs'],'pareto':aux['blind']['goal'],'old_checklist':blind['old']['pairs'],'tool_breadth':blind['breadth']['pairs']}
            for k,runs in [('initial_contract',[public[i]['status'] for i in ids]),('revised_contract',[revised[i]['status'] for i in ids]),('final_contract',[final[i]['status'] for i in ids])]:
                options[k]=[status_dir(a,z) for a,z in combinations(runs,2)]
            for ix,(i,j) in enumerate(combinations(range(8),2)):
                y=sign(T[i]-T[j]);layer='same_C' if sign(C[i]-C[j])==0 else 'different_C'
                old_delta=old_native[ids[i]]['R']-old_native[ids[j]]['R']
                if name=='official_rules' and y!=sign(old_delta):
                    changes['truth_sign_changed']+=1
                    changes['old_tie_to_direction' if sign(old_delta)==0 else 'direction_to_new_tie' if y==0 else 'opposite_nonzero']+=1
                for k,decs in options.items():
                    for c in (signs[k],windows[w][k],layers[layer][k]):pair_counts(c,decs[ix],y)
                if views[ids[i]]['goal']==views[ids[j]]['goal']:
                    collide['same_vec']+=1;collide['unequal']+=y!=0
            mean=sum(T)/len(T)
            for i,p in enumerate(order['adv']):
                y=sign(T[i]-mean)
                for c in (adv,windows[w]['advantage']):
                    pair_counts(c,p,y)
                    if y:
                        side='pos' if y>0 else 'neg';c[side]+=1;c[side+'_correct']+=p==y
            groups[t].append([(tuple(map(tuple,views[i]['goal'])),val) for i,val in zip(ids,T)])
        opt=Counter()
        for task,g in groups.items():
            fit=optimum(g,False);opt.update(fit);assert fit['upper']==fit['correct'],task
        summary[name]={'local_precision':accuracy,'directions':signs,'windows':windows,'completion_layers':layers,'order_advantage':adv,'goal_vector_collisions':collide,'goal_vector_oracle':opt};intervals[name]=ranges
    prev=get(OLD/'results_confirm.json')['total']['public'];p=summary['training']['directions']['public_order']
    assert (p['correct'],p['reverse'],p['false_split'])==(prev['pair_correct'],prev['pair_reversed'],prev['pair_false_tiebreak'])
    assert (intervals['training']['frozen_equal_share']['low_miss'],intervals['training']['frozen_equal_share']['high_miss'])==(34,33)
    for rid in ['9022eab1aefc46f6bd78335d0e7eb1f5','22a9130fd6d540c2bef96bc52598fd23','5faa544b0d5f4a4c8c52f0c78dcc8ac3','5b7630dcb4314df8b4a3aeb82cf8c87d']:
        r=rows[rid];d={'task':r['task'],'step':r['step'],'scope':owned[rid],'initial_status':public[rid]['status'],'revised_status':revised[rid]['status']}
        for name in modes:
            z=r['modes'][name];d[name]={'C':z['C'],'D':z['native']['D'],'T':z['C']-z['native']['D']}
        witness[rid]=d
    assert len(books)==77
    save('parity_rescored.json',dict(groups=len(books),changes=changes,summary=summary,bounds=intervals,witnesses=witness))
if __name__=='__main__':main()
