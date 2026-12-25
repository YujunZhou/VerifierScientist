"""G02 基座、Train-R 来源和分区。只有实机运行时解包许可的明细。"""
from __future__ import annotations

import hashlib
from importlib.metadata import version
import json
import re
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import prefix_probe as p

BASE_HEAD = "5c7bd437709c3f574a7660590c5ea5fdb84b91f7"
SHA = "d94f9d0dd1b938ccda7e88c0fb532e811c3690116629aa1c88106d3cda64bc14"
REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
DOMAINS = ("finance", "daily_life")
PARTS = ("P", "T")
DIMS = {"finance":(4,24), "daily_life":(4,8)}

def check(ok,reason):
    if not ok:
        raise ValueError(reason)

def revision(repo):
    """区分本次交付提交和 v3 接口的来源提交。离线归档由准备机记录版本。"""
    if (repo / ".git").exists():
        rev = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "--verify", "HEAD"], text=True
        ).strip()
    else:
        marker = repo / "REVISION"
        check(marker.is_file() and not marker.is_symlink(), "export from git with REVISION")
        rev = marker.read_text(encoding="ascii").strip()
    check(re.fullmatch(r"[a-f0-9]{40}", rev) and rev != BASE_HEAD, "G02 release revision")
    return rev

def load_repo(repo):
    check(repo.resolve() == Path(__file__).resolve().parents[1], "use this release's repository")
    # modules 逐字节校验实际导入的七份 v3 文件。project 另验来源包。
    v=p.modules(repo)
    check(v.rollout.HUB.count(p.ORIGINAL)==1 and v.spec['revision']==REV, "prompt & model")
    return v

def plan(v):
    result=[]
    for d in DOMAINS:
        parts=v.harness._partition(d)
        f=v.harness._families(d)
        check(tuple(len(parts[k]) for k in PARTS)==DIMS[d],"split size")
        check(not {f[k] for k in parts['P']} & {f[k] for k in parts['T']}, "family split")
        families=sorted({f[k] for a in PARTS for k in parts[a]})
        abbr=d[0].upper()
        for split in PARTS:
            for i,task in enumerate(parts[split],1):
                key=v.harness._id(task)
                check(key in v.harness._manifest(d,target=False)[split],"unrecognized task")
                result.append(SimpleNamespace(domain=d,split=split,key=key,alias=f'{split}{abbr}{i:02}',
                       family=f'{abbr}{families.index(f[task])+1:02}', counter=(task=='dl-t17'), c7=(task=='fin-t45')))
    check(len({r.key for r in result})==len({r.alias for r in result})==40,"unique")
    check(sum(r.counter for r in result)==sum(r.c7 for r in result)==1,"P anchor")
    return {r.alias:r for r in result}

def versions():
    check(sys.version_info[:2]==(3,11),'use project Python 3.11')
    d={k:version(k) for k in ('sglang','transformers','torch','safetensors','pyyaml','pydantic')}
    check(d["sglang"]=="0.5.12","SGLang")
    d['python']=sys.version.split()[0]
    return d

def verify_model(v,model):
    model=v.model._directory(model)
    check(v.models.PRIMARY=='Qwen/Qwen3.5-4B' and v.spec['revision']==REV,'HF revision')
    v.models.verify(model, v.spec["files"])
    check(v.model._inspect(model)[0]=='qwen3_5','model type')
    return v.model.model_digest(model)

def needed(v,rows,*,runtime):
    # 始终不选择 Q、V、T 的安全条件或对向终评。离线预检只查包索引。
    names=set()
    for d in DOMAINS:
        names.update(f'sources/{d}/{n}' for n in p.runtime_files(v.harness,d))
    for r in rows.values():
        check(r.domain in DOMAINS and r.split in PARTS and
              r.key in v.harness._manifest(r.domain,target=False)[r.split],'task split')
        for field in (['public','private']+(['security'] if r.split=='P' else []) if runtime else ['public']):
            names.add(f'sources/{r.domain}/{field}/{r.key}.json')
    return names

def project(v,repo,rows,tmp=None):
    # 官方 sources 的固定摘要覆盖人可见和控制端的全部成员。按名核对，只取许可子集。
    arch=repo/'bundles'/'sources.tar.gz'
    check(arch.is_file() and not arch.is_symlink() and arch.stat().st_size<=64000000,'archive')
    check(v.unpack.checksum(repo/'bundles','sources')==SHA,'bundle declaration')
    expected=needed(v,rows,runtime=True)
    with arch.open('rb') as raw:
        check(hashlib.file_digest(raw,'sha256').hexdigest()==SHA, 'bundle hash')
        raw.seek(0)
        total=0
        with tarfile.open(fileobj=raw,mode='r:gz') as files:
            seen=set()
            for i,x in enumerate(files):
                total+=x.size
                check(i<2500 and 0<=x.size and total<=64000000,'archive size')
                if x.name not in expected: continue
                check(x.isreg() and not x.issparse() and x.name not in seen,'entry')
                seen.add(x.name)
                if tmp is None: continue
                path=tmp/x.name
                path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
                with files.extractfile(x) as inp, path.open('xb') as dst:
                    dst.write(inp.read())
            check(seen==expected, 'source entries')
    if tmp is None: return
    for d in DOMAINS:
        base=(tmp/'sources'/d).resolve()
        check(v.harness.pin(base,d)==v.harness.NATIVE_SOURCE_PINS[d], 'source signature')
        for r in rows.values():
            if r.domain==d: r.folder=base
        # 原生类首次注册需串行，预热运行库不构建业务实例、不评分。
        code,_=v.harness._runtime_files(base/'multi_agent',d)
        v.harness._native(d,tuple(code.items()))
    cr=next(r for r in rows.values() if r.counter)
    p.roster_goal(json.loads(v.harness._checked(cr.folder,f'public/{cr.key}.json')))

    anchor=next(r for r in rows.values() if r.c7)
    pp_goal=json.loads(v.harness._checked(anchor.folder,f'public/{anchor.key}.json'))['goal']
    p.metadata('finance',pp_goal)
