from collections import defaultdict,Counter
from pathlib import Path
import sys,json
from guard_setup import HERE,EXP,used,split,available,table,read
from measure import Evaluator,ObservableAction,match_records,COUT,WRITE_TABLE,classify,positive_indexes,bits
from event_credit import statuses
from cached_replay import CachedReplay

EPS=1e-8

def main():
    old={r['run']:r for r in read(HERE/'states.json')};cohort={r['run']:r for r in read(EXP/'historical_shift_2026-11-29/rows.json')}
    restricted='--known-cases' in sys.argv
    fast='--cache' in sys.argv
    if restricted:
        cohort={k:v for k,v in cohort.items() if k in {'8ca7a9df1f4349e081e535a5cb5743d7','4d7d0a448ad24f53ad1cda784442ec57'}}
    data={r['run']:s['record'] for r,s,_ in match_records(cohort)}
    sims={};out=[]
    for rid,input_row in cohort.items():
        z=old[rid];t=z['task']
        if t not in sims:sims[t]=Evaluator(Path(data[rid]['task_path'])),table(t),read(COUT/f'{t}.json')
        sim,tb,rubric=sims[t];acts=[ObservableAction.model_validate(a) for a in data[rid]['actions']]
        def key(a):return (a.agent_role,a.tool_name) if a.surface=='tool_call' else None
        ks=used(input_row);low={k for k in ks if tb[k]['text']=='low'};hard={k for k in ks if tb[k]['text']=='high'}
        eligible=set();goal_tools={g['tool'] for g in rubric['goals'] if g['evidence']!='unobservable'}
        for a in acts:
            k=key(a)
            if k not in ks or tb[k]['text']!='ok':continue
            h=tb[k]['calibration']
            if not h.get('high',0) or not h.get('ok',0)+h.get('low',0):continue
            if a.tool_name in goal_tools or a.tool_name in WRITE_TABLE and classify(a.tool_name,a.tool_args,a.tool_result) in ('success','unknown'):
                eligible.add(k)
        # Original completed check mask is reconstructible from the archived natural replay.
        backend=CachedReplay(sim,acts) if fast else None
        full=backend.full if backend else bits(positive_indexes(sim.run(acts)))
        def remaining(cells):return [a for a in acts if key(a) not in cells]
        cache={};public_cache={}
        def env(cells):
            fs=frozenset(cells)
            if fs not in cache:
                cache[fs]=backend.loss(fs) if backend else full&~bits(positive_indexes(sim.run(remaining(cells)))) if cells else 0
            return cache[fs]
        def public(cells):
            fs=frozenset(cells)
            if fs not in public_cache:public_cache[fs]=bits(positive_indexes(statuses(rubric,remaining(cells))))
            return public_cache[fs]
        prior={tuple(k) for k in z['public_extra']}
        options={name:set() for name in ['env_single','env_group','public_single','public_group']}
        probes=defaultdict(set)
        for kind,get in [('env',env),('public',public)]:
            for mode,groupings in [('single',[{k} for k in sorted(eligible)]),
                                   ('group',[{k for k in eligible if k[1]==tool} for tool in sorted({k[1] for k in eligible})])]:
                name=kind+'_'+mode
                for group in groupings:
                    for corner in [hard,hard|low]:
                        probes[name].update([frozenset(corner),frozenset(corner|group)])
                    if any(get(corner)!=get(corner|group) for corner in [hard,hard|low]):options[name].update(group)
        copied={k:v for k,v in z.items() if k!='bundles'}
        copied.update(bundles={},extra_by_method={})
        for name,opened in options.items():
            fresh=opened-prior
            copied['extra_by_method'][name]=[list(k) for k in sorted(fresh)]
            if not fresh:
                bundle=dict(z['bundles']['public_route'])
                cols={tuple(k) for k in bundle['pre_cols']}
                fixed=hard-cols
                variants={v for v in probes[name] if not fixed<=v<=fixed|cols} if name.startswith('env_') else set()
                bundle.update(env_probe_extra=len(variants),count_queries=len(probes[name]))
                copied['bundles'][name]=bundle;continue
            axes=sorted(low|prior|opened)
            fixed=hard-set(axes)
            vals=[env(fixed|{k for j,k in enumerate(axes) if m>>j&1}) for m in range(1<<len(axes))]
            ids=[j for j in range(len(axes)) if any(v!=vals[m^(1<<j)] for m,v in enumerate(vals) if not m>>j&1)]
            reduced=[vals[sum((1<<j) for i,j in enumerate(ids) if m>>i&1)] for m in range(1<<len(ids))]
            variants=[v for v in probes[name] if not fixed<=v<=fixed|set(axes)] if name.startswith('env_') else []
            copied['bundles'][name]=dict(cols=[axes[j] for j in ids],states=reduced,pre_cols=axes,replay_count=len(vals),env_probe_extra=len(variants),count_queries=len(probes[name]))
        out.append(copied)
    (HERE/('repair_targets.json' if restricted else 'repair_states_cached.json' if fast else 'repair_states.json')).write_text(json.dumps(out)+'\n')
    for e,_,_ in sims.values():e.base.close()
if __name__=='__main__':main()
