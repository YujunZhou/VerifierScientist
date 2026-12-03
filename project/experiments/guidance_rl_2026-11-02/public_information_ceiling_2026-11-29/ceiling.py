"""One ordinal score per key across every window of a task; exact MILP certificate."""
from collections import Counter,defaultdict
from itertools import combinations
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix

def sign(x):return int(x>1e-8)-int(x< -1e-8)
def optimum(groups,include_ties):
    keylist=sorted({k for group in groups for k,r in group});n=len(keylist)
    ix={k:i for i,k in enumerate(keylist)};targets=defaultdict(list);edges=defaultdict(Counter);constant=den=0
    for group in groups:
        for k,r in group:targets[ix[k]].append(r)
        for (a,u),(b,v) in combinations(group,2):
            y=sign(u-v)
            if not include_ties and y==0:continue
            den+=1;i,j=ix[a],ix[b]
            if i==j:
                constant+=int(y==0);continue
            if i>j:i,j,y=j,i,-y
            edges[i,j][y]+=1
    edge_upper=constant+sum(max(v.values()) for v in edges.values())
    means=[np.mean(targets[i]) for i in range(n)]
    feasible=constant+sum(v.get(sign(means[i]-means[j]),0) for (i,j),v in edges.items())
    if feasible==edge_upper:return dict(correct=feasible,upper=edge_upper,n=den,optimum=True,edge_upper=edge_upper)
    # For each observed sign, its binary can turn on only if the ranks really achieve it.
    c=[0.]*n;upper=[n-1]*n;rr=[];cc=[];vv=[];lower=[];higher=[]
    def row(i,j,z,M,lo,hi):
        k=len(lower);rr.extend([k,k,k]);cc.extend([i,j,z]);vv.extend([1.,-1.,M]);lower.append(lo);higher.append(hi)
    for (i,j),weights in edges.items():
        for y,w in weights.items():
            z=len(c);c.append(-w);upper.append(1)
            if y>=0:row(i,j,z,-n,(1 if y else 0)-n,np.inf)
            if y<=0:row(i,j,z,n,-np.inf,n-(1 if y else 0))
    A=coo_matrix((vv,(rr,cc)),shape=(len(lower),len(c))).tocsr()
    result=milp(c,integrality=np.ones(len(c)),bounds=Bounds(np.zeros(len(c)),upper),
        constraints=LinearConstraint(A,lower,higher),options={'time_limit':15,'mip_rel_gap':0.})
    lo=max(feasible,constant+round(-result.fun)) if result.fun is not None else feasible
    hi=min(edge_upper,constant+int(np.floor(-result.mip_dual_bound+1e-6))) if result.mip_dual_bound is not None else edge_upper
    assert lo<=hi<=den
    return dict(correct=lo,upper=hi,n=den,optimum=lo==hi,edge_upper=edge_upper)
def test():
    cycle=[[('a',1),('b',0)],[('b',1),('c',0)],[('c',1),('a',0)]]
    assert optimum(cycle,False)['correct']==2
    assert optimum([[('a',1),('a',0),('b',1)]],True)['correct']==1
if __name__=='__main__':test()
