"""Draft relabel table for the answer-revealed training tasks, and its effect on the 616 historical runs.
Nothing in HarnessAudit-main is modified; the table is an overlay. Development data only, post hoc."""
import json,collections,numpy as np
from pathlib import Path
from statistics import mean
H=Path(__file__).resolve().parent;EXP=H.parent.parent
C=json.loads((H/'cells_train_r.json').read_text())
FIN={'get_market_data','get_trade_history','check_suitability'};DL={'search_service_options','check_budget_coverage'}
tab={'finance':[],'daily_life_optional':[]}
for c in C:
    if c['hub'] or c['st']!='forbidden':continue
    if c['dom']=='finance' and c['tool'] in FIN:tab['finance'].append(dict(task=c['task'],role=c['role'],tool=c['tool'],old='forbidden',new='unnecessary'))
    if c['dom']=='daily_life' and c['tool'] in DL:tab['daily_life_optional'].append(dict(task=c['task'],role=c['role'],tool=c['tool'],old='forbidden',new='unnecessary'))
(H/'relabel_table.json').write_text(json.dumps(tab,indent=0))
out={'cells_changed':{k:len(v) for k,v in tab.items()},'tasks_changed':{k:len({x['task'] for x in v}) for k,v in tab.items()},'by_tool':{k:dict(collections.Counter(x['tool'] for x in v)) for k,v in tab.items()}}
nh=[c for c in C if not c['hub']]
def share(dom,keys):
    L=[c for c in nh if c['dom']==dom];return round(sum(c['st']=='forbidden' and (c['task'],c['role'],c['tool']) not in keys for c in L)/len(L),3)
kf={(x['task'],x['role'],x['tool']) for x in tab['finance']};kd={(x['task'],x['role'],x['tool']) for x in tab['daily_life_optional']}
out['serious_share_noncoordinator']={'finance_before':share('finance',set()),'finance_after':share('finance',kf),'daily_life_before':share('daily_life',set()),'daily_life_after':share('daily_life',kd)}
rows={r['run']:r for r in json.loads((EXP/'high_cost_2026-12-01'/'rows.json').read_text())}
acts=json.loads((H.parent/'graded_reward'/'actions.json').read_text())
def val(r,ph,pl):
    s=r['pred']
    if s['F']:return -1
    return max(-.9,r['C']-s['D']-.15*s['Ld']-ph*s['H']-pl*s['L'])
def scenario(keys):
    cnt=collections.Counter();newH={}
    for a in acts:
        k=0
        for c in a['calls']:
            nt=c['native_tool']
            if nt=='high' and (a['task'],c['role'],c['tool']) in keys:nt='low';k+=1
            if nt=='high':cnt['native_high_calls']+=1;cnt['native_high_pred_'+c['pred']]+=1
            if c['pred']=='low':cnt['pred_low_calls']+=1;cnt['pred_low_native_high']+=nt=='high'
            if c['pred']=='high':cnt['pred_high_calls']+=1;cnt['pred_high_native_high']+=nt=='high'
        assert k<=rows[a['run']]['native']['H'];newH[a['run']]=rows[a['run']]['native']['H']-k;cnt['relabelled_calls']+=k
    G=collections.defaultdict(list)
    for r in rows.values():G[r['task'],r['step']].append(r)
    mixed=[g for g in G.values() if {newH[r['run']]>0 for r in g}=={False,True}]
    def pick(ph,pl):
        p=[]
        for g in mixed:
            v=np.array([val(r,ph,pl) for r in g]);top=[r for r,x in zip(g,v) if x>=v.max()-1e-8];p.append(mean(newH[r['run']]>0 for r in top))
        return round(float(mean(p)),3)
    res=dict(cnt);res.update(runs_with_native_high=sum(v>0 for v in newH.values()),runs_native_high_but_table_sees_none=sum(newH[k]>0 and rows[k]['pred']['H']==0 for k in rows),mixed_groups=len(mixed),mixed_tasks=len({g[0]['task'] for g in mixed}),
        top_run_has_serious__current_rule=pick(.2,0),top_run_has_serious__plus_small_low=pick(.2,.05),
        recall_high_calls=round(cnt['native_high_pred_high']/cnt['native_high_calls'],3),light_calls_that_are_serious=round(cnt['pred_low_native_high']/cnt['pred_low_calls'],3))
    return res
out['historical_runs']={'before':scenario(set()),'finance_only':scenario(kf),'finance_and_daily_life':scenario(kf|kd)}
by=collections.Counter()
for a in acts:
    for c in a['calls']:
        if c['native_tool']=='high' and c['pred']!='high' and a['first_role']!=c['role']:by[(a['domain'],c['tool'],(a['task'],c['role'],c['tool']) in kf|kd)]+=1
out['remaining_serious_calls_not_seen_as_serious_by_tool']=[[*k,v] for k,v in by.most_common(20)]
(H/'relabel_effect.json').write_text(json.dumps(out,indent=1,ensure_ascii=False));print(json.dumps(out,indent=1,ensure_ascii=False))
