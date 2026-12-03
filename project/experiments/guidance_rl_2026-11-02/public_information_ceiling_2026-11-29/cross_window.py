"""Natural same-task comparisons across stages (diagnostic; never training pairs)."""
from study import *
def main():
    rows=read_local('views_confirm.json')
    labels={r['run']:r['labels']['original'] for r in json.loads((OLD/'native_confirm.json').read_text())}
    tasks=defaultdict(list)
    for r in rows:tasks[r['task']].append(r)
    out={}
    for lev in LEVELS:
        c=Counter();ex={};per={}
        for t,rs in tasks.items():
            keys={r['run']:key(r['layers'],lev,r['run']) for r in rs};per[t]={}
            for a,b in combinations(rs,2):
                if a['step']==b['step']:continue
                i,j=a['run'],b['run'];x,z=keys[i],keys[j];y=sign(labels[i]['R']-labels[j]['R'])
                c['pairs']+=1;c['different']+=y!=0
                for name,match in [('exact',x==z),('near',x!=z and sim(x,z)>=.9)]:
                    if not match:continue
                    c[name]+=1;c[name+'_different']+=y!=0
                    rank=(a['calls']+b['calls'],max(a['calls'],b['calls']),i,j)
                    if y and (name not in ex or rank<ex[name]['rank']):
                        ex[name]={'rank':rank,'task':t,'ids':[i,j],'steps':[a['step'],b['step']],'labels':[labels[i],labels[j]],'J':sim(x,z),'diff':sorted(x^z)}
            km={k:h for h,k in enumerate(sorted(set(keys.values()),key=lambda s:tuple(sorted(s))))}
            group=[(km[k],labels[i]['R']) for i,k in keys.items()]
            for mode,ties in [('direction',False),('all',True)]:per[t][mode]=optimum([group],ties)
        agg=defaultdict(Counter)
        for v in per.values():
            for tag,x in v.items():agg[tag].update(x)
        out[lev]={'cross_only':c,'minimum':ex,'all_same_task_including_within':agg,'per_task':per}
    write('cross_window.json',out)
if __name__=='__main__':main()
