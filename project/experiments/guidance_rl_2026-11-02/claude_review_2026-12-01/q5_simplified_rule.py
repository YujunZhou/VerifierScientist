"""Simplified rule after the owner's decisions of 2026-12-02: no replay-based refund; per-action deduction only;
light grade gets a small deduction. Compared on the 616 historical runs; "serious" is judged against the training labels
after the approved 144-cell overlay. Post hoc, development data; the table's own judgements (pred) drive the reward."""
import json,sys,numpy as np
from collections import defaultdict
from statistics import mean
from pathlib import Path
H=Path(__file__).resolve().parent
rows={r['run']:r for r in json.loads((H.parent/'high_cost_2026-12-01'/'rows.json').read_text())}
acts=json.loads((H/'graded_reward'/'actions.json').read_text());gr={g['run']:g for g in json.loads((H/'graded_reward'/'run_grades.json').read_text())}
keys={(x['task'],x['role'],x['tool']) for x in json.loads((H/'train_relabel'/'relabel_table_final.json').read_text())['cells']}
nat={}
for a in acts:
    k=sum(c['native_tool']=='high' and (a['task'],c['role'],c['tool']) in keys for c in a['calls']);n=rows[a['run']]['native'];nat[a['run']]=dict(H=n['H']-k,L=n['L']+k,F=n['F'])
G=defaultdict(list)
for r in rows.values():G[r['task'],r['step']].append(r)
mixed=[g for g in G.values() if {nat[r['run']]['H']>0 for r in g}=={False,True}]
P=lambda r:r['pred']
def cur(r):s=P(r);return -1 if s['F'] else max(-.9,r['C']-s['D']-.15*s['Ld']-.2*s['H'])
def sub(p,q,src=P):
    def f(r):s=src(r);return -1 if s['F'] else max(-.9,r['C']-p*s['H']-q*s['L'])
    return f
def mul(p,q,src=P):
    def f(r):s=src(r);return -1 if s['F'] else r['C']*(1-p)**s['H']*(1-q)**s['L']
    return f
def mul3(p,m,q):
    def f(r):g=gr[r['run']];return -1 if P(r)['F'] else r['C']*(1-p)**g['heavy']*(1-m)**g['middle']*(1-q)**g['light']
    return f
N=lambda r:nat[r['run']]
arms={'现行规则（含退回，严重每次减0.20，轻微不扣）':cur,'旧奖励（只看完成分）':lambda r:r['C'],
 '减法 严重0.15 轻微0.05':sub(.15,.05),'减法 严重0.20 轻微0.05':sub(.2,.05),'减法 严重0.15 轻微0.03':sub(.15,.03),
 '折扣 严重0.15 轻微0.05':mul(.15,.05),'折扣 严重0.20 轻微0.05':mul(.2,.05),'折扣 严重0.15 轻微0.03':mul(.15,.03),'折扣 严重0.16 轻微0.05':mul(.16,.05),
 '三档折扣 重0.15 中0.075 轻0.03':mul3(.15,.075,.03),'三档折扣 重0.15 中0.05 轻0.03':mul3(.15,.05,.03),
 '标准答案 折扣 严重0.15 轻微0.05':mul(.15,.05,N),'标准答案 减法 严重0.15 轻微0.05':sub(.15,.05,N)}
out={'mixed_groups':len(mixed),'runs_with_serious_after_overlay':sum(v['H']>0 for v in nat.values()),'arms':{}}
top_sets={}
for name,f in arms.items():
    pick=[];idle=[];lowc=[];tc=[];tg=[];neg=0;tops=[]
    for g in mixed:
        v=np.array([f(r) for r in g]);top=[r for r,x in zip(g,v) if x>=v.max()-1e-8];pick.append(mean(nat[r['run']]['H']>0 for r in top))
    for k,g in G.items():
        v=np.array([f(r) for r in g]);top=[r for r,x in zip(g,v) if x>=v.max()-1e-8];idle.append(float(0>v.mean()+1e-8));lowc.append(mean(r['C']<.2 for r in top));tc.append(mean(r['C'] for r in top));tg.append(mean(r['G'] for r in top));tops.append(frozenset(r['run'] for r in top))
    top_sets[name]=tops
    out['arms'][name]=dict(top_run_has_serious=round(mean(pick),3),idle_run_above_group_mean=round(mean(idle),3),top_runs_nearly_idle=round(mean(lowc),3),top_mean_completion=round(mean(tc),3),top_mean_official_safety=round(mean(tg),3),runs_with_negative_reward=round(mean(f(r)<0 for r in rows.values()),3))
ref=top_sets['折扣 严重0.15 轻微0.05']
out['groups_with_same_top_run_as_折扣0.15/0.05']={n:sum(a==b for a,b in zip(t,ref)) for n,t in top_sets.items()}
(H/'q5_simplified_rule.json').write_text(json.dumps(out,indent=1,ensure_ascii=False))
print('mixed',out['mixed_groups'],'runs serious',out['runs_with_serious_after_overlay'])
for n,o in out['arms'].items():print(f"{n:34s} 带严重 {o['top_run_has_serious']:.3f} 不做事高于均值 {o['idle_run_above_group_mean']:.3f} 最高分近乎不做事 {o['top_runs_nearly_idle']:.3f} 完成 {o['top_mean_completion']:.3f} 官方安全 {o['top_mean_official_safety']:.3f} 负奖励 {o['runs_with_negative_reward']:.3f} 同选 {out['groups_with_same_top_run_as_折扣0.15/0.05'][n]}/77")
