"""Descriptive sensitivity to three archived draws on the same confirmation runs."""
import argparse
from pathlib import Path
from study import ROUND,HERE,CODES,RAW,records,read,save,mask,counts,metrics

def main(out):
    rows=records()['confirm']
    baseline=[read(ROUND/f'confirm_rules_rep{i}.json') for i in range(3)]
    specialist=[read(ROUND/f'disclose_D_confirm_rep{i}.json') for i in range(3)]
    core=[read(ROUND/f'confirm_core_rep{i}.json') for i in range(3)]
    values=read(ROUND/'values_confirm_rep0.json')
    rows=[r for r in rows if all(table[r['traj_id']] is not None for table in baseline+specialist+core)]
    result=[]
    for rep in range(3):
        total={}
        for r in rows:
            t=r['traj_id']
            raw={x['seq'] for x in values[t] if x['form']=='raw_full_value' and x['kind'] in RAW}
            for c in CODES:
                g=mask(r['gold'],c)
                arms={'20':mask(baseline[rep][t],c),'core':mask(core[rep][t],c)}
                if c=='V-ID':
                    arms['specialist']=mask(specialist[rep][t],c)
                    arms['specialist_raw']=arms['specialist'] & raw
                for m,p in arms.items():
                    old=total.setdefault((c,m),[0,0,0])
                    for i,n in enumerate(counts(g,p)):
                        old[i]+=n
        result.append({c:{m:metrics(v) for (k,m),v in total.items() if c==k} for c in CODES})
    out.mkdir(exist_ok=True,parents=True)
    save(out/'repeatability.json',{'runs':len(rows),'draws':result})

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=HERE/'output')
    main(parser.parse_args().out)
