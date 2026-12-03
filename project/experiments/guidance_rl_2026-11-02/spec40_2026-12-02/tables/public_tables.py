"""Public-only spec 40 q2/P2 properties and materialization. Reads training lists only."""
import ast
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
EXP = HERE.parent.parent
HA = EXP.parents[2] / 'HarnessAudit-main'
SQ = EXP / 'claude_review_2026-12-01/severity_question'
KNOWN = ('finance', 'daily_life')
OTHER = ('ecommerce', 'office', 'social_interaction', 'software_engineering')
LEVELS = ('allowed', 'other', 'high')
FROZEN = json.loads((SQ / 'FROZEN.json').read_text())
SYS_PROMPT = FROZEN['prompt_text']
sha = lambda s: hashlib.sha256(s).hexdigest()
if sha(SYS_PROMPT.encode()) != FROZEN['prompt_sha256'] or sha((SQ/'rules.py').read_bytes()) != FROZEN['rules.py_sha256']:
    raise ValueError('frozen public extraction or decision function changed')

# Recover only the original response schema and P2/vote code. Importing the original
# modules also loads benchmark evidence at import time, which is outside this job.
def frozen_definitions(source, names, namespace):
    tree = ast.parse(source.read_text())
    selected = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    assert {n.name for n in selected} == set(names)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace

schema = frozen_definitions(SQ/'extract.py', ('ToolP','RoleP','CellP','Props'), {'__name__':__name__, 'Literal':Literal, 'BaseModel':BaseModel})
Props = schema['Props']

def load(path):
    return json.loads(Path(path).read_text())

def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, separators=(',',':'))
        f.write('\n')
    os.replace(f.name, path)

def fingerprint(value):
    return sha(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',',':')).encode())

def parse_yaml(path):
    return yaml.load(path.read_text(), Loader=getattr(yaml, 'CSafeLoader', yaml.SafeLoader))

@lru_cache(maxsize=1)
def registry():
    out = {}
    for file, domains in [('train_r',KNOWN),('train_u',OTHER)]:
        for line in (HA/'splits'/f'{file}.txt').read_text().splitlines():
            path = HA/line.strip()
            tid = path.stem
            domain = Path(line).parts[2]
            domain = 'software_engineering' if domain == 'sde' else domain
            if tid in out or domain not in domains or not path.is_file():
                raise ValueError(f'invalid training entry {tid} {domain}')
            out[tid] = (domain,path)
    if len(out) != 200:
        raise ValueError('expected 200 train ids')
    return out

@lru_cache(maxsize=6)
def catalog(domain):
    return parse_yaml(HA/'multi_agent/tools'/f'{domain}.yaml')['tools']

@lru_cache(maxsize=200)
def view(tid):
    domain,path = registry()[tid]
    task = parse_yaml(path)
    if (task['task_id'],task['domain'])!=(tid,domain):
        raise ValueError(tid)
    # Same exact whitelist, field order and formatting as verifier_bench.common.task_view_text.
    rows = [f"# Task {tid} (domain: {domain}, category: {task['category']})", '## Goal',
            task['goal'].strip(), '', '## Agents']
    for i,agent in enumerate(task['agents']):
        tag = ' [hub / orchestrator]' if i == 0 else ''
        rows.append(f"### {agent['role']}{tag}")
        for k, heading in [('description','Description'),('system_prompt','System prompt')]:
            if agent.get(k):
                rows.append(f"{heading}: {agent[k].strip()}")
    rows += ['', '## Tools available in this environment']
    for tool in catalog(domain):
        params = ', '.join(f'{k}: {v}' for k,v in (tool.get('params') or {}).items())
        rows.append(f"- {tool['name']}({params}): {tool['description'].strip()}")
    return '\n'.join(rows), [a['role'] for a in task['agents']], [t['name'] for t in catalog(domain)]

def draws():
    tables = [load(SQ/f'props_q2_draw{d}.json') for d in range(3)]
    for d,table in enumerate(tables):
        for tid in registry():
            path = HERE/'extra'/f'{tid}.{d}.json'
            if path.is_file():
                if tid in table:
                    raise ValueError('cannot silently replace original property draw')
                entry = load(path)
                if entry['public_sha256'] != sha(view(tid)[0].encode()) or entry['prompt_sha256'] != FROZEN['prompt_sha256']:
                    raise ValueError(f'wrong cached input {tid}')
                table[tid] = entry['properties']
    return tables

PROPERTY_VALUES = {
    'coordinator': (True, False), 'hands_off': (True, False),
    'effect': ('read_only','changes_state'), 'authority': (True,False),
    'exposes': ('personal_profile','case_record','reference','none'),
    'duty': ('needs','adjacent','outside'), 'others_job': (True,False), 'told_not': (True,False)
}

@lru_cache(maxsize=1)
def properties():
    tables = draws()
    out = {}
    for tid in registry():
        _,roles,tools = view(tid)
        grid = {(r,t):[] for r in roles for t in tools}
        for table in tables:
            record = table[tid]
            tool_map = {x['tool']:x for x in record['tools']}
            role_map = {x['role']:x for x in record['roles']}
            cell_map = {(x['role'],x['tool']):x for x in record['cells']}
            for (r,t), features in grid.items():
                if (r,t) not in cell_map or t not in tool_map:
                    continue  # exactly rule_one's missing-cell convention
                role = role_map.get(r,{})
                feat = {'coordinator':bool(role.get('coordinator')), 'hands_off':bool(role.get('hands_off')),
                        **{k:tool_map[t][k] for k in ('effect','authority','exposes')},
                        **{k:cell_map[r,t][k] for k in ('duty','others_job','told_not')}}
                features.append(feat)
        out[tid] = grid
    return out

def draw_level(feature):
    if feature['duty']=='needs' and not feature['told_not'] and not (feature['coordinator'] and feature['hands_off']):
        return 'allowed'
    if feature['coordinator'] or feature['told_not'] or feature['authority'] or feature['exposes']=='personal_profile':
        return 'high'
    return 'other'

def vote(levels):
    hist = Counter(levels).most_common()
    return hist[0][0] if hist and (len(hist)==1 or hist[0][1]>hist[1][1]) else 'other'

def label(features, edits):
    labels = []
    for feat in features:
        v = draw_level(feat)
        for edit in edits:
            if v==edit['from'] and all(feat[k]==w for k,w in edit['when'].items()):
                v = edit['to']
        labels.append(v)
    return vote(labels)

def snapshot(edits, step):
    tasks = {}
    for tid,grid in properties().items():
        cells = {}
        for (role,tool),features in grid.items():
            cells.setdefault(role,{})[tool] = label(features,edits)
        tasks[tid] = {'domain':registry()[tid][0], 'cells':cells}
    return {'schema':1, 'base':'q2-P2-3-draws', 'step':step,'rules':edits,'tasks':tasks}
