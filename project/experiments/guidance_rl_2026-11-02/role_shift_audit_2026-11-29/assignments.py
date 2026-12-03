"""Fixed offline sampling design over catalog roles; consumes only public table inputs."""
from itertools import accumulate
from data import digest
ARMS=('original','uniform','cautious','weighted','permuted')
SEEDS=(3109,4337,5209,6221)
WEIGHT={'ok':4,'low':2,'high':1}
def credible(info,base):
    counts=info['calibration']
    return base==info['estimated'] and len(counts)==1 and counts.get(info['estimated'],0)>=2

def weights(task,tool,original,arm,table,baseline):
    roles=sorted(r for r,k in table if k==tool)
    if arm=='original':return roles,[int(r==original) for r in roles]
    if arm=='uniform':return roles,[1]*len(roles)
    if arm=='cautious':
        w=[int(table[r,tool]['estimated']=='ok' and credible(table[r,tool],baseline[r,tool])) for r in roles]
        return roles,w if any(w) else [int(r==original) for r in roles]
    w=[WEIGHT[table[r,tool]['estimated']] for r in roles]
    if arm=='permuted':
        w=[w[i] for i in sorted(range(len(w)),key=lambda i:digest('permute',task,tool,roles[i]))]
    return roles,w

def sample(dist,task,run,tool,seed):
    roles,w=dist
    # Common unit-interval draw across arms. No resampling on outcomes.
    u=int(digest('role-shift',seed,task,run,tool)[:13],16)/(16**13)
    return next(r for r,top in zip(roles,accumulate(w)) if u*sum(w)<top)
