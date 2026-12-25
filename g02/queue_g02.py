"""一次配对块一次领取。跨节点使用同一 POSIX 文件系统，不用网络调度服务。"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import random
import secrets
import time
from sources_g02 import check

def encoded(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(',',':')).encode()

def digest(obj):
    return hashlib.sha256(encoded(obj)).hexdigest()

def write_once(path,data):
    """先写同目录新文件再用硬链接发布。失败不覆盖已有记录。"""
    tmp=path.with_name('.'+path.name+'.'+secrets.token_hex(8))
    try:
        with tmp.open('xb') as f:
            f.write(encoded(dict(data=data,sha256=digest(data)))+b'\n')
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)

def read(path):
    check(path.is_file() and not path.is_symlink(), 'record')
    x=json.loads(path.read_bytes())
    check(set(x)=={'data','sha256'} and digest(x['data'])==x['sha256'],'record checksum')
    return x['data']

def base_n(row):
    return 8 if row.split=='P' else 4

def jobs(rows, wave):
    return [(r.alias,j+base_n(r)*wave) for r in rows.values() for j in range(0,base_n(r),2)]

def tag(job):
    return '%s_%02d'%job

def output(root,job):
    return root/'blocks'/(tag(job)+'.json')

def signal(blocks, row):
    """对称判断有无可复测分歧，不按更好的一侧或新流结果选题。"""
    base=[b for b in blocks if b['task']==row.alias and b['wave']==0]
    n=base_n(row)
    if sorted(b['start'] for b in base)!=list(range(0,n,2)):
        return 'pending'
    roots=[r for b in base for r in b['roots']]
    check(len(roots)==n,'base pair count')
    def diff(a,b):
        for k in (['C','Y','handoff_no_direct','protocol_bad','bad','limit','worker_writes']+
                  (['B','WB'] if row.split=='P' else [])):
            if a[k] is not None and b[k] is not None and a[k]!=b[k]:
                return True
        return False
    # 故障主导时不把重复采样当修复。任一上游可完整走完的根才计入。
    good=[r for r in roots if any(not r[k]['bad'] and not r[k]['limit'] for k in 'ABH')]
    if len(good)*2<n:
        return 'protocol'
    upstream=sum(diff(r['A'],r['B']) or diff(r['A'],r['H']) for r in good)
    # 只用预先指定的 J 对 R 触发正文复测，避免四选一放大噪声。
    body=sum(r['B']['handoff'] and r['J']['changed'] and diff(r['B'],r['J']) for r in good)
    noise=sum(r['B']['handoff'] and diff(r['B'],r['R']) for r in good)
    disagreement=0
    for b in base:
        methods=b['selector']['methods']
        when=b['roots'][1]
        if not any(not when[k]['bad'] and not when[k]['limit'] for k in 'ABH'):continue
        if methods and all(methods[k]['valid'] and methods[k]['stable'] and not methods[k]['fallback'] for k in ('Revised','Recheck')):
            x,y=(methods[k]['choice'] for k in ('Revised','Recheck'))
            disagreement+=int(x!=y and diff(when[x],when[y]))
    if disagreement>=2: return 'selector'
    if body>=2 and body>noise: return 'body'
    if upstream>=2: return 'upstream'
    return 'no_signal'

EXPAND=('selector','body','upstream')

def wave_of(row,start):
    return int(start>=base_n(row))

def decision(root,row):
    path=root/'decisions'/(row.alias+'.json')
    if path.exists():
        x=read(path)
        check(x['task']==row.alias and x['rule'] in EXPAND+('no_signal','protocol'), 'wave result')
        return x['rule']
    paths=[output(root,(row.alias,i)) for i in range(0,base_n(row),2)]
    if not all(x.exists() for x in paths):
        return 'pending'
    rule=signal([read(x) for x in paths],row)
    if rule=='pending': return rule
    try:
        write_once(path,dict(task=row.alias,rule=rule))
    except FileExistsError:
        check(read(path)==dict(task=row.alias,rule=rule), 'expansion race')
    return rule

def available(root,rows,seed):
    """先做主批，再按已完成题目的预注册规则生成追加。无全局阶段屏障。"""
    ordered=jobs(rows,0)
    rng=random.Random(seed)
    rng.shuffle(ordered)
    for job in ordered:
        if not output(root,job).exists() and not (root/'claims'/tag(job)).exists():
            yield job
    aliases=sorted(rows)
    rng.shuffle(aliases)
    for name in aliases:
        row=rows[name]
        if decision(root,row) in EXPAND:
            for i in range(base_n(row),2*base_n(row),2):
                job=(name,i)
                if not output(root,job).exists() and not (root/'claims'/tag(job)).exists():
                    yield job

def claim(root,rows,seed,owner):
    if (root/'PAUSE').exists():return None
    for job in available(root,rows,seed):
        if (root/'PAUSE').exists():return None
        dst=root/'claims'/tag(job)
        try: dst.mkdir(mode=0o700)
        except FileExistsError: continue
        if output(root,job).exists():
            continue
        write_once(dst/'owner.json',dict(owner=owner,job=tag(job),start=time.time()))
        return job
    return None
