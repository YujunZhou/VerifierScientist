"""Verify public-only requests and locally saved judgments against response receipts."""
import hashlib
from targeted_review import OUT,PROMPT,read,dump
def main():
    tasks=read(OUT/'inputs.json')
    identifiers=set();cost=0.0
    for token,v in tasks.items():
        decision=read(OUT/f'{token}.json');receipt=decision['receipt']
        from pathlib import Path
        p=Path(receipt['path'])
        assert hashlib.sha256(p.read_bytes()).hexdigest()==receipt['sha256']
        x=read(p);request=x['request']
        q=v['visible']+'\nPairs for review\n'+'\n'.join(f'{i}. {r} / {t}' for i,(r,t) in enumerate(v['pairs'],1))
        assert request['input']==q and request['instructions']==PROMPT
        assert sorted(x['parsed']['cells'],key=lambda a:a['number'])==decision['answers']
        identifiers.add(x['response']['id']);cost+=x['usd_upper']
    assert len(identifiers)==len(tasks)==30
    dump(OUT/'../paid_receipts.json',dict(requests=len(tasks),unique_responses=len(identifiers),usd_upper=round(cost,9),all_inputs_reconstructed=True))
    print(len(identifiers),cost)
if __name__=='__main__':main()
