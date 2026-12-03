from collections import Counter
from common import *
def run(group):
    raw=read(f'A_states_{group}.json');metrics=read(f'A_metrics_{group}.json')
    tasks={};examples={};c=Counter()
    for t,rs in raw.items():
        per=Counter()
        for r,s in zip(rs,metrics[t]):
            y=s['y'];w=r['w'];dg=r['diagnostic'];n=len(r['unknown'])
            single=r['states'][0];bw=s['blanket_hi']-s['blanket_lo'];width=s['hi']-s['lo']
            pos=y>EPS;loss_low=value(dg['low_answer'],w)
            per.update(n=1,assignments=len(r['states']),low_present=bool(n),positive=pos,covered=s['covered'],
                       positive_covered=pos and s['covered'],point_equal=abs(s['point']-y)<EPS,point_over=s['point']>y+EPS,
                       over=s['overcharge'],under=s['underbound'],blanket_covered=s['blanket_lo']-EPS<=y<=s['blanket_hi']+EPS,
                       wide=width>EPS,width=width,blanket=bw,per_width=s['per_hi']-s['per_lo'],
                       n_items=s['n_items'],uncertain_items=s['uncertain_items'],item_misses=s['item_misses'],
                       reverse=s['reverse'],edges=s['edges'],corner_bad=s['corner_missed_extreme'],
                       branches=bool(s['reverse']),nonlow_mismatch=bool(dg['wrong_ok'] or dg['wrong_high']),
                       nonlow_affects_amount=abs(loss_low-y)>EPS,nonlow_affects_item=dg['low_answer']!=dg['truth'],
                       vot_diff=dg['vot']!=dg['truth'],low_truth_fix_ok_matches=dg['fix_ok']==dg['truth'],
                       low_truth_fix_high_matches=dg['fix_high']==dg['truth'])
            if not s['covered'] or s['reverse'] or abs(loss_low-y)>EPS:
                examples[r['id']]={'task':t,'n_low':n,'lo':s['lo'],'hi':s['hi'],'y':y,'witness':s['witness'],'wrong_ok':len(dg['wrong_ok']),'wrong_high':len(dg['wrong_high']),
                                   'correct_all_low':loss_low,'also_fix_ok':value(dg['fix_ok'],w),'also_fix_high':value(dg['fix_high'],w)}
        tasks[t]=per;c.update(per)
    ci_by={k:ci([v[k]/v['n'] for v in tasks.values()]) for k in ['width','blanket','covered','over','under']}
    ci_by['delta_width']=ci([(v['width']-v['blanket'])/v['n'] for v in tasks.values()])
    save(f'A_summary_{group}.json',{'total':c,'task_intervals':ci_by,'examples':examples,'per_task':tasks})
    print(group,c,ci_by['delta_width'])
if __name__=='__main__':
    import sys
    run(sys.argv[1])
