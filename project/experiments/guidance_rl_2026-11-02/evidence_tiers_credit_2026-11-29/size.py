from collections import Counter
from pathlib import Path
import json
import sys
HERE=Path(__file__).resolve().parent
EXP=HERE.parent
sys.path.insert(0,str(EXP/'verifier_evidence_2026-11-29'))
from public_runtime import build_permissions
def read(p):return json.loads(p.read_text())
def table(t):
    ev=EXP/'verifier_evidence_2026-11-29'
    domain='finance' if t.startswith('fin-') else 'daily_life'
    return build_permissions(domain,t,read(ev/'full_tables'/f'{t}_scientist.json')['labels'],read(ev/'development_memory.json'))
def main():
    rows=read(EXP/'historical_shift_2026-11-29/rows.json')
    tables={t:table(t) for t in {r['task'] for r in rows}}
    result=[]
    for r in rows:
        tab=tables[r['task']]
        used={(role,tool) for role,tool,_,_,_ in r['cells']}
        sizes=[sum(tab[k]['upgraded'] for k in used),sum(tab[k]['estimated']=='low' for k in used),sum(tab[k]['text']=='low' for k in used)]
        result.append(sizes)
    for ix in range(3):print(max(s[ix] for s in result),sum(2**s[ix] for s in result),Counter(s[ix] for s in result))
if __name__=='__main__':main()
