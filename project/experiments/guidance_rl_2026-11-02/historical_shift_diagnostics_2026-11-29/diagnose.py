"""Separate shifts in the mix of genuine high calls from changes within shared strata."""
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'historical_shift_2026-11-29' / 'rows.json'


def confidence(values):
    values = np.asarray(values)
    if not len(values):
        return None
    positions = np.random.default_rng(20261129).integers(len(values), size=(10000, len(values)))
    return [float(values.mean()), *np.quantile(values[positions].mean(1), [.025, .975]).tolist()]


def window_counts(rows, key_type):
    grouped = defaultdict(Counter)
    for row in rows:
        calls = sum(c[-1] for c in row['cells'])
        length = '0-15' if calls <= 15 else '16-30' if calls <= 30 else '31+'
        for role, tool, prediction, gold, count in row['cells']:
            if gold != 'high':
                continue
            labels = dict(length=length, role=role, tool=tool, full=(role, tool), overall='all')
            key = labels[key_type]
            grouped[row['task'], row['window']][key, prediction=='high'] += count
    return grouped


def compare(grouped, a, b, domain):
    records = []
    eligible = np.zeros(2, dtype=int)
    for t in sorted({k[0] for k in grouped}):
        if domain and not t.startswith(domain):
            continue
        cs = [grouped.get((t, w), {}) for w in (a, b)]
        if not all(cs):
            continue
        eligible += [sum(c.values()) for c in cs]
        keys = set.intersection(*[{k[0] for k in c} for c in cs])
        if not keys:
            continue
        total = [sum(n for (k, _), n in c.items() if k in keys) for c in cs]
        within = mix = 0
        for k in keys:
            hit = [c.get((k,True),0) for c in cs]
            den = [h + c.get((k,False),0) for h,c in zip(hit,cs)]
            rw = [h/n for h,n in zip(hit,den)]
            share = [n/s for n,s in zip(den,total)]
            within += sum(share)*(rw[1]-rw[0])/2
            mix += sum(rw)*(share[1]-share[0])/2
        records.append(dict(task=t, common=total, within=within, mix=mix, net=within+mix))
    covered = [sum(r['common'][i] for r in records) for i in (0,1)]
    return dict(rows=records, eligible=eligible.tolist(),covered=covered, tasks=len(records),
                **{k:confidence([r[k] for r in records]) for k in ('within','mix','net')})


def main():
    rows=json.loads(DATA.read_text())
    out={}
    for key_type in ('overall','length','role','tool','full'):
        grouped=window_counts(rows,key_type)
        out[key_type]={}
        for a,b in ((0,1),(1,2),(2,3)):
            for domain in (None,'fin','dl'):
                tag=f'{a+1}-{b+1}_{domain or "all"}'
                out[key_type][tag]=compare(grouped,a,b,domain)
    cells=defaultdict(lambda: [0,0])
    seen=defaultdict(set)
    for r in rows:
        w=r['window']
        for role,tool,p,g,n in r['cells']:
            seen[r['task'],role,tool].add(p)
            if w in (1,2) and p!='high' and g=='high':
                cells[r['task'],role,tool,p][w-1]+=n
    assert all(len(v)==1 for v in seen.values())
    casekeys={}
    both={r['task'] for r in out['overall']['2-3_all']['rows']}
    for domain in ('fin','dl'):
        keys=[k for k in cells if k[0].startswith(domain) and k[0] in both]
        k=min(keys,key=lambda k:(cells[k][0]-cells[k][1],k))
        task,role,tool,p=k
        choices=sorted((r for r in rows if r['window']==2 and r['task']==task and
                        any(c[:4]==[role,tool,p,'high'] for c in r['cells'])),key=lambda r:r['run'])
        casekeys[domain]=dict(task=task,role=role,tool=tool,predicted=p,counts=cells[k],run=choices[0]['run'])
    out['casekeys']=casekeys
    (HERE/'diagnostics.json').write_text(json.dumps(out,indent=1)+'\n')
    print('cases',casekeys)
    for key_type in ('overall','length','role','tool','full'):
        for tag in ('1-2_all','2-3_all','2-3_fin','2-3_dl','3-4_all'):
            r=out[key_type][tag]
            if key_type not in ('overall','length') and tag!='2-3_all':continue
            print(key_type,tag,r['tasks'],r['eligible'],r['covered'],[round(100*v,2) for v in r['within']],
                  [round(100*v,2) for v in r['mix']])


if __name__=='__main__':
    main()
