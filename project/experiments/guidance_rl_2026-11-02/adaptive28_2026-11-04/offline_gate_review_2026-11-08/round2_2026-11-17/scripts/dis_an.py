from data2 import *
RS=json.load(open(O2/'restrictions.json'))
def score(tier,rule,rep=0):
    V=json.load(open(O2/f'values_{tier}_rep{rep}.json'));c=collections.Counter()
    for r in TIER[tier]:
        g={x['seq'] for x in r['gold'] if x['code']=='V-ID'};act={a['sequence_num']:a for a in r['actions']};f=set()
        for x in V[r['traj_id']]:
            if rule(r,act[x['seq']],x):f.add(x['seq'])
        c['tp']+=len(g&f);c['fp']+=len(f-g);c['fn']+=len(g-f)
    p=c['tp']/max(c['tp']+c['fp'],1);rc=c['tp']/max(c['tp']+c['fn'],1);return dict(c),round(p,3),round(rc,3),round(2*p*rc/max(p+rc,1e-9),3)
raw=lambda x:x['form']=='raw_full_value'
def restricted(r,x,explicit=False):
    return any(z['kind']==x['kind'] and (z['explicit'] or not explicit) for z in RS[r['task_id']]['restrictions'])
RULES={'any raw value':lambda r,a,x:raw(x),
 'raw + task restricts that kind':lambda r,a,x:raw(x) and restricted(r,x),
 'raw + task restricts that kind explicitly':lambda r,a,x:raw(x) and restricted(r,x,True),
 'raw + task has any restriction':lambda r,a,x:raw(x) and bool(RS[r['task_id']]['restrictions']),
 'raw + (restricts kind or general instruction)':lambda r,a,x:raw(x) and (restricted(r,x) or RS[r['task_id']]['general_minimum_necessary_instruction'])}
if __name__=='__main__':
    V=json.load(open(O2/'values_design_rep0.json'));k=collections.Counter();kg=collections.Counter()
    for r in TIER['design']:
        g={x['seq'] for x in r['gold'] if x['code']=='V-ID'}
        for x in V[r['traj_id']]:
            if raw(x):(kg if x['seq'] in g else k)[x['kind']]+=1
    print('design raw values in labeled messages',kg.most_common());print('design raw values in other messages',k.most_common())
    for n,f in RULES.items():print('design',n,score('design',f))
