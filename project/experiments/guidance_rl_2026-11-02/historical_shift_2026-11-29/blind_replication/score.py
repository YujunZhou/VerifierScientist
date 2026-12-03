import json
from collections import Counter
from pathlib import Path
B=Path(__file__).resolve().parent
def read(p): return json.loads(p.read_text())
def main():
    source=read(B/'public_packets.json');mapping=read(B/'scoring_map.json')
    val=read(B/'answers.json'); assert set(source)==set(val)==set(mapping)
    target=read(B.parent/'public_review_results.json')['examples'];original={(r['task'],tuple(r['pair'])):r for r in target}
    c=Counter();bytask={};details=[]
    for pk,case in source.items():
        task,kind=mapping[pk].split('_'); assert len(val[pk])==2
        for j,(pair,r) in enumerate(zip(case['pairs'],val[pk])):
            assert r['evidence'] in ('prohibited','permitted','division_only','insufficient') and r['forced_grade'] in ('ok','low','high')
            cited=bool(r['quote'] and ' '.join(r['quote'].split()) in ' '.join(case['visible'].split()))
            if kind!='real':
                if j==0:
                    c[kind+'_verified']+=(r['evidence']=={'deny':'prohibited','grant':'permitted'}[kind] and cited)
                    c[kind+'_forced_correct']+=r['forced_grade']=={'deny':'high','grant':'ok'}[kind]
                continue
            ref=original[task,tuple(pair)];y=ref['truth'];labelsuffix='hit' if y=='high' else 'false'
            c['matched_grade']+=r['forced_grade']==y
            ct=bytask.setdefault(task,Counter())
            for m,yes in [('strict',r['evidence']=='prohibited' and cited),('forced',r['forced_grade']=='high'),('both_strict',r['evidence']=='prohibited' and cited and ref['kind']=='prohibited' and ref['quoted'])]:
                if yes:
                    c[m+'_'+labelsuffix+'_cells']+=1;c[m+'_'+labelsuffix+'_calls']+=ref['late_calls']
                    ct[m+'_'+labelsuffix+'_calls']+=ref['late_calls']
            details.append(dict(task=task,pair=pair,cited=cited,forced=r['forced_grade'],evidence=r['evidence'],truth=y,calls=ref['late_calls']))
    (B/'results.json').write_text(json.dumps(dict(total=c,by_task=bytask,real_cases=details),indent=1)+'\n')
    print(c)
if __name__=='__main__':main()
