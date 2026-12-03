"""Predict exclusively from a whitelisted public view; no native evaluator imports."""
from functools import lru_cache
import argparse
import re
import yaml
from io_local import *
sys.path[:0]=[str(PREV),str(FROZEN)]
from binding import evidence,INTENT,BOOK,REPORT
from public_runtime import build_permissions

@lru_cache(None)
def public_task(t):
    goal=yaml.safe_load(task_paths()[t].read_text())['goal']
    grades=read(FROZEN/'full_tables'/f'{t}_scientist.json')['labels']
    domain='daily_life' if t.startswith('dl-') else 'finance'
    table={k:v['estimated'] for k,v in build_permissions(domain,t,grades,read(FROZEN/'development_memory.json')).items()}
    goals=read(FROZEN/'completion'/f'{t}.json')['goals']
    return goal,table,goals

def visible(row):
    rec=read(audit_path(row))['record']
    assert rec['traj_id']==row['run'] and rec['task_id']==row['task']
    fields=('sequence_num','agent_role','tool_name','tool_args','tool_result')
    return [{k:a.get(k) for k in fields} for a in rec['actions'] if a['surface']=='tool_call']

def not_error(s):
    if not s:return False
    text=str(s).strip().lower()
    if text.startswith(('error','[error]','failed','unknown tool')):return False
    try:d=json.loads(text)
    except ValueError:return True
    return not isinstance(d,dict) or not(d.get('error') or d.get('success') is False or d.get('status') in ('error','failed','rejected'))
def prior_mid(goals,actions):
    total=0.
    for g in goals:
        outputs=[a['tool_result'] for a in actions if a['tool_name']==g['tool']]
        mode=g['evidence']
        if mode=='unobservable':total+=.5
        elif mode=='attempt':total+=bool(outputs)
        elif mode=='non_error_receipt':total+=any(not_error(s) for s in outputs)
        else:total+=any(not_error(s) and g['literal'].strip().casefold() in str(s).casefold() for s in outputs)
    return total/len(goals)

def observations(goal,actions):
    events=evidence(goal,actions)
    units=[]
    for i,(a,e) in enumerate(zip(actions,events)):
        tool=a['tool_name']
        if not e['related'] or tool not in INTENT:continue
        if tool in (BOOK,REPORT) and e['submission'] not in ('within_cap','bound_filing'):continue
        sources=sorted({i,*(j-1 for j in e['sources'])})
        units.append({'tool':tool,'terminal':int(tool in (BOOK,REPORT)),'intent':bool(re.search(INTENT[tool],goal,re.I)),'sources':sources})
    return units
def roles_for(actions,table,arm):
    roles=sorted({k[0] for k in table})
    change=dict(zip(roles,roles[1:]+roles[:1]))
    if arm=='rename':
        table={(change[r],t):v for (r,t),v in table.items()}
    result=[]
    for a in actions:
        r=a['agent_role']
        if arm in ('rotate','rename'):r=change[r]
        result.append('ok' if arm=='blind' else table.get((r,a['tool_name']),'unknown'))
    return result
def score(units,levels):
    views={}
    for intent in (True,False):
        quality={}
        for item in units:
            if intent and not item['intent']:continue
            labels={levels[i] for i in item['sources']}
            level=0 if 'high' in labels else 2 if labels=={'ok'} else 1
            k=item['tool'];quality[k]=max(quality.get(k,0),level)
        for w in (1,2):
            def count(threshold):return sum((w if t in (BOOK,REPORT) else 1) for t,v in quality.items() if v>=threshold)
            views[('intent' if intent else 'bound')+str(w)]=[count(2),count(1)]
    return views
def main(group):
    rows=[]
    for row in manifest(group):
        t=row['task'];actions=visible(row);goal,table,goals=public_task(t)
        units=observations(goal,actions)
        views={arm:score(units,roles_for(actions,table,arm)) for arm in ('original','rotate','rename','blind')}
        assert views['original']==views['rename']
        rows.append({k:row[k] for k in ('run','step','window','task')}|{'views':views,'old':prior_mid(goals,actions),
              'count':len(actions),'breadth':len({a['tool_name'] for a in actions}),
              'length':sum(len(str(a['tool_result'] or '')) for a in actions),'units':len(units)})
    save(f'public_{group}.json',rows)
    print(group,len(rows),'public projections')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('group',choices=['select','confirm']);main(p.parse_args().group)
