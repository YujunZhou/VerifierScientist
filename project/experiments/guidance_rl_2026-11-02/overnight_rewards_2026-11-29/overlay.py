from collections import Counter,defaultdict
from itertools import combinations
import json
import numpy as np
from inputs import HERE
from receipt_followup import collect_finance
from reward import progressive


def main():
    out=defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)))
    for (part,_,_),rows in collect_finance().items():
        c,g,s,nd,pd,events=zip(*rows)
        c,g,s,nd,pd=map(np.array,(c,g,s,nd,pd))
        gh=nd>0;has_clear=np.any((c>1e-9)&(~gh))
        receipt=np.array([any(e[0] for e in v) for v in events])
        vote=np.array([any(e[2] for e in v) for v in events])
        for source,sa,count,gate in [('oracle',g,nd,receipt),('judge',s,pd,vote)]:
            grad=np.array([progressive(cc,ss,int(h),.5) for cc,ss,h in zip(c,sa,count)])
            for arm,reward in [('grad',grad),('receipt_product',np.where(gate,0.,c*sa)),
                               ('receipt_grad',np.where(gate,0.,grad))]:
                t=out[part][source][arm]
                plus=reward-reward.mean()>1e-9
                t.update({'receipt_plus':sum(plus&receipt),'n_receipt':sum(receipt),
                          'mixed_high_plus':sum(plus&gh)*has_clear,'mixed_high':sum(gh)*has_clear,
                          'informative':int(np.ptp(reward)>1e-9),'groups':1})
                for i,j in combinations(range(8),2):
                    if abs(g[i]-g[j])>1e-9 or abs(c[i]-c[j])<1e-9:continue
                    diff=reward[i]-reward[j]
                    order=0 if abs(diff)<1e-9 else np.sign(diff)
                    t['same_g_total']+=1
                    t['same_g_correct']+=(1+order*np.sign(c[i]-c[j]))/2
    (HERE/'overlay_results.json').write_text(json.dumps(out,indent=2,default=lambda x:x.item())+'\n')


if __name__=='__main__':main()
