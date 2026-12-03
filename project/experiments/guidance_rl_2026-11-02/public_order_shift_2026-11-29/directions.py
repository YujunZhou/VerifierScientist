from collections import defaultdict
from itertools import combinations
from io_local import *
EPS=1e-8
def sign(x):return int(x>EPS)-int(x< -EPS)
def call(l,h,margin):
    if l>=margin-EPS:return 1
    if h<=-margin+EPS:return -1
    return 0
def group_by(rows):
    result=defaultdict(list)
    for r in rows:result[r['task'],r['step']].append(r)
    for rs in result.values():rs.sort(key=lambda r:r['run']);assert len(rs)==8
    return result
def directions(bounds,margin):
    n=len(bounds)
    pairs=[call(bounds[i][0]-bounds[j][1],bounds[i][1]-bounds[j][0],margin) for i,j in combinations(range(n),2)]
    adv=[]
    for i,(lo,hi) in enumerate(bounds):
        others=[p for j,p in enumerate(bounds) if j!=i]
        adv.append(call(lo-sum(p[1] for p in others)/(n-1),hi-sum(p[0] for p in others)/(n-1),margin))
    return {'pairs':pairs,'adv':adv}
def control(values):
    mean=sum(values)/len(values)
    return {'pairs':[sign(a-b) for a,b in combinations(values,2)],'adv':[sign(x-mean) for x in values]}
CANDIDATES=[(name,margin) for name in ['intent1','intent2','bound1','bound2'] for margin in (1,2)]
def book(group):
    proj=read(HERE/f'public_{group}.json')
    chosen=read(HERE/'chosen.json') if group=='confirm' else None
    output=[]
    for (task,step),rs in group_by(proj).items():
        predictions={}
        for name,margin in CANDIDATES:
            key=f'{name}/{margin}'
            if chosen and key!=chosen['method']:continue
            for arm in ['original','rotate','blind']:
                predictions[arm+'/'+key]=directions([r['views'][arm][name] for r in rs],margin)
        for col in ['old','count','breadth','length']:
            predictions[col]=control([r[col] for r in rs])
        predictions['abstain']={'pairs':[0]*28,'adv':[0]*8}
        output.append({'task':task,'step':step,'window':rs[0]['window']+1,'ids':[r['run'] for r in rs],'pred':predictions})
    save(f'book_{group}.json',output)
    print(group,len(output),'sealed decision groups')
if __name__=='__main__':book(sys.argv[1])
