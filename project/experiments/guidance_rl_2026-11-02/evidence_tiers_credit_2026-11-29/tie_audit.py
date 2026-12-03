"""Count every direction, including assertions on true ties."""
from itertools import combinations
from collections import defaultdict,Counter
from analyze import HERE,w,stats,ARMS
import json
def audit():
    groups=defaultdict(list)
    for r in json.loads((HERE/'states.json').read_text()):
        if r['kind']=='natural':groups[r['task'],r['window']].append(r)
    total=defaultdict(Counter)
    for g in groups.values():
        assert len(g)==8
        for a,b in combinations(g,2):
            y=(a['C']-w(a,a['truth']))-(b['C']-w(b,b['truth']))
            for arm in ARMS:
                x,z=stats(a,arm),stats(b,arm)
                lower=a['C']-x['hi']-(b['C']-z['lo'])
                upper=a['C']-x['lo']-(b['C']-z['hi'])
                direction=1 if lower>1e-8 else -1 if upper < -1e-8 else 0
                c=total[arm];c['pairs']+=1
                if abs(y)<1e-8:c['ties']+=1
                if direction:
                    c['declared']+=1
                    c['false_tie']+=abs(y)<1e-8
                    c['opposite']+=direction*y < -1e-8
                    c['correct']+=direction*y >1e-8
    (HERE/'tie_audit.json').write_text(json.dumps(total,indent=1)+'\n')
    print(dict(total))
if __name__=='__main__':audit()
