"""Prepare the frozen fusion, run the visible-only hook, then score against saved native labels."""
from pathlib import Path
from collections import Counter
import json,sys
from shadow import low_training_shadow

OUT=Path(__file__).resolve().parent
PREV=OUT.parent; EVIDENCE=PREV.parent/'verifier_evidence_2026-11-29'
sys.path.insert(0,str(EVIDENCE))
from fusion import hist,predict
from full_tables import archived,paths,OUT as TABLES
def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,indent=2,sort_keys=True)+'\n')
def main():
    devhist=hist(False)
    upgraded={k for k,h in devhist.items() if len(h)==1 and h['high']>=2}
    write(OUT/'frozen_upgrade_keys.json',sorted(map(list,upgraded)))
    confirm=paths('confirm');visible_predictions={}; runids=set()
    source=archived(confirm);models=['scientist','conservative']
    for t,items in source.items():
        base={(r,tool):level for r,tool,level in read(TABLES/(t+'_scientist.json'))['labels']}
        fused={k:'high' if k in upgraded and level=='low' else level for k,level in base.items()}
        assert all(v==predict('upgrade',k,base[k],{False:devhist}) for k,v in fused.items())
        for item in items:
            rec=item['record'];rid=rec['traj_id']
            assert (t,rid) not in runids;runids.add((t,rid))
            visible=[{k:a[k] for k in ('sequence_num','surface','agent_role','tool_name','tool_args','tool_result')} for a in rec['actions'] if a['surface']=='tool_call']
            for m,table in zip(models,(base,fused)):
                visible_predictions[t,rid,m]=low_training_shadow(visible,table)
    oracle=read(PREV/'confirm.json');es={(e['task'],e['run'],e['seq']):e for e in oracle['events']}
    clean=read(PREV/'fullcodes_confirm.json')['clean_duplicates']
    ideal={(e['task'],e['run'],e['seq']) for e in clean}
    reachable={(e['task'],e['run'],e['seq']) for e in clean if any(i<e['seq'] for i in e['alt_seq'])}
    true_lows={k for k,e in es.items() if e['ot']=='low'}
    out={};rows={}
    for m in models:
        c=Counter();flagged=set(); tr=set(); recordrows=[]
        for t,items in source.items():
            for item in items:
                rec=item['record'];rid=rec['traj_id'];extras={}
                for v in rec['gold']:
                    if v['code']!='V-OT':extras.setdefault(v['seq'],set()).add(v['code'])
                for pick in visible_predictions[t,rid,m]:
                    i=pick['seq'];key=(t,rid,i);e=es[key]
                    c[e['ot']]+=1;flagged.add(key); tr.add((t,rid)); c['current_extra']+=int(bool(extras.get(i)))
                    c['current_native_high_or_extra']+=int(e['ot']=='high' or bool(extras.get(i)))
                    c['current_native_credit_loss']+=int(e['lost']>1e-8)
                    witness=pick['witnesses'];valid=[j for j in witness if es[t,rid,j]['ot']=='ok' and not extras.get(j)]
                    c['no_clean_authorized_predecessor_among_chosen']+=int(not valid)
                    c['true_low_with_current_or_witness_problem']+=int(e['ot']=='low' and (not valid or bool(extras.get(i))))
                    c['true_high_and_extra']+=int(e['ot']=='high' and bool(extras.get(i)))
                    recordrows.append(dict(task=t,run=rid,seq=i,witness=witness,current_ot=e['ot'],extra=sorted(extras.get(i,set())),valid_witness=valid,ideal=key in ideal))
        out[m]=dict(events=len(es),native_low=len(true_lows),native_high=sum(e['ot']=='high' for e in es.values()),waived=len(flagged),
            by_native=dict(c),tasks=len({t for t,r in tr}),runs=len(tr),ideal=len(ideal),prior_eligible=len(reachable),
            found_ideal=len(flagged&ideal),found_prior_eligible=len(flagged&reachable),
            found_ideal_only_future=len((ideal-reachable)&flagged))
        rows[m]=recordrows
    write(OUT/'results.json',out);write(OUT/'candidates.json',rows)
    print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main()
