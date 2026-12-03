"""Fill missing q2 public inputs through the existing metered client. Resume per draw."""
import argparse
import collections
import concurrent.futures
from public_tables import *

def report(tables):
    per = {}
    for domain in KNOWN+OTHER:
        tids = [t for t,(d,_) in registry().items() if d==domain]
        per[domain] = {'tasks':len(tids),'draws_present':[sum(t in s for t in tids) for s in tables],
                       'cells':sum(len(view(t)[1])*len(view(t)[2]) for t in tids)}
    return per

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--fill',action='store_true')
    p.add_argument('--workers',type=int,default=6)
    args=p.parse_args()
    tables=draws()
    print('coverage',report(tables),flush=True)
    missing=[(t,i) for t in sorted(registry()) for i,s in enumerate(tables) if t not in s]
    if missing and not args.fill:
        return
    if missing:
        sys.path.insert(0,str(EXP/'adaptive28_2026-11-04/code_v4'))
        from guidance_rl.client import OpenAIClient
        from guidance_rl.optimize import _call
        cfg=load(EXP/'adaptive28_2026-11-04/training_config_v5.json')
        options={**cfg['api'],'max_usd':246,'max_calls':400000}
        if Path(options['budget_file']).resolve()!=EXP/'api_budget.json':
            raise ValueError('wrong global ledger')
        print('missing',len(missing),'ledger at start',load(options['budget_file'])['spent'],flush=True)
        def extract(key):
            tid,i=key
            public=view(tid)[0]
            client=OpenAIClient(options)
            obj=_call(client,SYS_PROMPT,public,Props,model=cfg['optimization']['generator_model'],
                      tag='spec40-public:'+tid,salt=f'severity_question_2026-12-02:q2:draw{i}')
            dump(HERE/'extra'/f'{tid}.{i}.json',{'public_sha256':sha(public.encode()),
                 'prompt_sha256':FROZEN['prompt_sha256'],'properties':obj.model_dump(),'receipt':client.last_receipt})
            return key
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for n,key in enumerate(pool.map(extract,missing),1):
                if n%12==0: print('completed',n,'of',len(missing),flush=True)
    completed=draws()
    s=snapshot([],0)
    frozen=frozen_definitions(SQ/'rules.py',('index','rule_one','vote'),{'collections':collections})
    mapping={'assigned':'allowed','low':'other','high':'high'}
    checked=0
    missing_votes=Counter()
    for tid,grid in properties().items():
        for (r,t),features in grid.items():
            orig=frozen['vote']([frozen['rule_one'](d[tid],r,t,'P2') for d in completed])
            if s['tasks'][tid]['cells'][r][t]!=mapping[orig]:
                raise ValueError(f'P2 parity failure {tid} {r} {t}')
            checked+=1
            missing_votes[3-len(features)]+=1
    if missing_votes.get(3,0):
        raise ValueError(f'cells without any property evidence {missing_votes}')
    dump(HERE/'snapshot_000.json',s)
    dump(HERE/'coverage.json',{'coverage':report(completed),'frozen_rule_checked_cells':checked,
        'missing_draw_count_per_cell':missing_votes,'snapshot_sha256':sha((HERE/'snapshot_000.json').read_bytes()),
        'historical':report([load(SQ/f'props_q2_draw{d}.json') for d in range(3)]),
        'new_response_draws':len(list((HERE/'extra').glob('*.json')))})
    print('verified',checked,'cells',dict(missing_votes),flush=True)

if __name__=='__main__':
    main()
