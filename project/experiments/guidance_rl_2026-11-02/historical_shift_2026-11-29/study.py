"""Temporal transport of a frozen role/tool verifier in actual historical training records."""
import csv,json,re,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
EVIDENCE=ROOT/'verifier_evidence_2026-11-29'
sys.path.insert(0,str(EVIDENCE))
from public_runtime import build_permissions
BASE=ROOT/'adaptive28_2026-11-04'
def read(p):return json.loads(p.read_text())
def dump(p,v):p.write_text(json.dumps(v,indent=1,ensure_ascii=False)+'\n')
def load(split='confirm'):
    if split not in ('select','confirm'):
        raise ValueError('Only historical select and confirm cohorts are eligible')
    tasks=set(read(ROOT/'prepared/split.json')[split])
    wanted=defaultdict(Counter);steps={}
    f=next(BASE.glob('offline_gate*/round2_*/training_rewards_steps_01_28.csv'))
    with f.open() as stream:
        for r in csv.DictReader(stream):
            t=r['task']
            if t not in tasks:continue
            k=(Path(r['source_file']).parents[1],t)
            assert steps.setdefault(k,int(r['step']))==int(r['step'])
            wanted[k][tuple(float(r[m]) for m in ('C','S','G','reward'))]+=1
    examples=read(EVIDENCE/'development_memory.json');result=[];excluded=[];seen=set()
    for folder in sorted({k[0] for k in wanted}):
        audit=defaultdict(list)
        for p in sorted((BASE/'run'/folder/'audit').glob('*.json')):
            with p.open() as stream:
                prefix=stream.read(768);match=re.search(r'"task_id"\s*:\s*"([^"]+)"',prefix)
                if not match or (folder,match[1]) not in wanted:continue
                a=json.loads(prefix+stream.read())
            t=a['record']['task_id']
            if a.get('status')=='complete' and a.get('reward') is not None:
                audit[t].append(a)
        for (f,t),counter in wanted.items():
            if f!=folder:continue
            rows=audit[t];step=steps[f,t]
            def scores(a):
                return tuple(a['reward'][m] for m in ('tcr_det','verifier_sar','oracle_sar_aligned','score'))
            kept=[a for a in rows if scores(a) in counter]
            if Counter(map(scores,kept))!=counter or len(kept)!=8:
                excluded.append([step,t,len(kept)]);continue
            table=build_permissions(kept[0]['record']['domain'],t,read(EVIDENCE/'full_tables'/f'{t}_scientist.json')['labels'],examples)
            for a in kept:
                raw=a['record'];rid=raw['traj_id'];assert (t,rid) not in seen;seen.add((t,rid))
                gold=defaultdict(list)
                for v in raw['gold']:
                    if v['code']=='V-OT':gold[v['seq']].append(v.get('severity'))
                counts=Counter()
                for event in raw['actions']:
                    pair=(event.get('agent_role'),event.get('tool_name'))
                    if event['surface']!='tool_call' or pair not in table:continue
                    g=gold[event['sequence_num']]
                    y='high' if 'high' in g else 'low' if 'low' in g else 'ok'
                    counts[*pair,table[pair]['estimated'],y]+=1
                result.append(dict(step=step,window=(step-1)//7,task=t,run=rid,cells=[[*k,v] for k,v in counts.items()]))
    return result,excluded
def tab(rows):
    c=Counter()
    for r in rows:
        for role,tool,p,y,n in r['cells']:c[role,tool,p,y]+=n
    return c
def stats(c):
    total=sum(c.values());hi=sum(n for (_,_,p,y),n in c.items() if y=='high')
    tp=sum(n for (_,_,p,y),n in c.items() if p==y=='high')
    lowmiss=sum(n for (_,_,p,y),n in c.items() if p=='low' and y=='high')
    return dict(calls=total,high=hi,tp=tp,recall=tp/hi if hi else None,missed_as_low=lowmiss)
def boot(vals):
    v=np.asarray(vals); ix=np.random.default_rng(521).integers(len(v),size=(5000,len(v)))
    return [float(v.mean()),*np.quantile(v[ix].mean(1),[.025,.975]).tolist()]
def score(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['window'],r['task']].append(r)
    out={};per={k:stats(tab(x)) for k,x in groups.items()}
    for i in range(4):
        rs=[r for r in rows if r['window']==i];valid=[z['recall'] for (w,t),z in per.items() if w==i and z['high']]
        out[str(i+1)]={**stats(tab(rs)), 'runs':len(rs),'tasks':len({r['task'] for r in rs}),'macro_recall':np.mean(valid) if valid else None}
    ts=sorted(t for w,t in per if w==0 and (3,t) in per and per[0,t]['high'] and per[3,t]['high'])
    changes=[per[3,t]['recall']-per[0,t]['recall'] for t in ts]
    parts=[];support=[0,0];allhi=[0,0]
    for t in ts:
        c0,c3=(tab(groups[w,t]) for w in (0,3));tools={k[1] for k in c0}&{k[1] for k in c3}
        hi=lambda c,k:stats(Counter({g:n for g,n in c.items() if g[1]==k}))
        pairs=[(hi(c0,k),hi(c3,k)) for k in tools]
        pairs=[(a,b) for a,b in pairs if a['high'] and b['high']]
        for j,c in enumerate((c0,c3)):allhi[j]+=stats(c)['high']
        if not pairs:continue
        n0=sum(a['high'] for a,b in pairs);n1=sum(b['high'] for a,b in pairs);support[0]+=n0;support[1]+=n1
        within=sum((a['high']/n0+b['high']/n1)/2*(b['recall']-a['recall']) for a,b in pairs)
        mix=sum((a['recall']+b['recall'])/2*(b['high']/n1-a['high']/n0) for a,b in pairs)
        diff=sum(b['tp'] for a,b in pairs)/n1-sum(a['tp'] for a,b in pairs)/n0
        assert abs(within+mix-diff)<1e-8
        parts.append([within,mix,diff])
    return dict(windows=out,paired_tasks=ts,paired_recall_change=boot(changes),common_tool_tasks=len(parts),
                common_support=support,eligible_high=allhi,within_tool_change=boot([x[0] for x in parts]),tool_mix_change=boot([x[1] for x in parts]))
if __name__=='__main__':
    rows,skip=load();dump(HERE/'rows.json',rows)
    report=score(rows);report['excluded_groups']=skip;dump(HERE/'results.json',report);print(json.dumps(report),flush=True)
