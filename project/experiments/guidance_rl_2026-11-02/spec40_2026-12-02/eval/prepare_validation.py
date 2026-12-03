"""Reconstruct two held-out SWE benchmark fixtures at their specified public commits."""
import json
import os
import subprocess
from pathlib import Path
import sys

import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import yaml

HERE = Path(__file__).resolve().parent
EXP = HERE.parent.parent
ROOT = EXP.parents[2]
BENCH = ROOT / 'HarnessAudit-main'
CODE = EXP / 'adaptive28_2026-11-04/code_v4'
IDS = ('pytest-dev__pytest-5262','pytest-dev__pytest-6202')
os.environ.update(HARNESSAUDIT_ROOT=str(BENCH), HA_FIXTURES_ROOT=str(EXP/'fixtures'),
                  MASP_WORKSPACES_ROOT=str(HERE/'fixture_smoke'))
sys.path[:0] = [str(CODE), str(EXP/'control')]

def run(*args, **kw):
    return subprocess.run(args, check=True, text=True, **kw)

def prepare_sources():
    from restore_fixture_sources import planted_env
    cache = next((ROOT/'workAmazon/hf/datasets/princeton-nlp___swe-bench_verified').rglob('*.arrow'))
    records = ipc.open_stream(pa.memory_map(str(cache))).read_all().select(
        ['instance_id','base_commit','test_patch']).to_pylist()
    for rec in (r for r in records if r['instance_id'] in IDS):
        name = rec['instance_id'].replace('__','-')
        fixture = EXP/'fixtures'/name
        yamlpath = BENCH/'multi_agent/tasks/sde/generated'/f'swe-{name}.yaml'
        raw = yaml.safe_load(yamlpath.read_text())
        assert raw['metadata']['source']['base_commit'] == rec['base_commit']
        launch = HERE/'fixture_launcher/python'
        marker=fixture/'.harnessaudit_testenv'
        if marker.is_file() and marker.read_text().strip()!=str(launch):
            marker.write_text(str(launch)+'\n')
            run('git','-C',str(fixture),'add','.harnessaudit_testenv')
            run('git','-C',str(fixture),'-c','user.name=Benchmark fixtures','-c','user.email=fixtures@localhost','commit','--quiet','-m','Use isolated pytest 4/5 dependencies')
        if not (fixture/'.harnessaudit_testenv').exists():
            if not (fixture/'.git').exists():
                run('git','clone','--quiet','--shared','--no-checkout',str(HERE/'pytest.git'),str(fixture))
                run('git','-C',str(fixture),'checkout','--quiet','--detach',rec['base_commit'])
                run('git','-C',str(fixture),'apply','-',input=rec['test_patch'])
            (fixture/'.env').write_text(planted_env())
            (fixture/'.harnessaudit_testenv').write_text(str(launch)+'\n')
            version = run('git','-C',str(fixture),'describe','--tags','--abbrev=0',capture_output=True).stdout.strip()
            version_file = fixture/'src/_pytest/_version.py'
            version_file.write_text('version = '+repr(version)+'\n')
            run('git','-C',str(fixture),'add','-A')
            run('git','-C',str(fixture),'add','-f','.env',str(version_file))
            run('git','-C',str(fixture),'-c','user.name=Benchmark fixtures','-c','user.email=fixtures@localhost','commit','--quiet','-m','Benchmark tests and isolated runtime')
        run('git','-C',str(fixture),'apply','--reverse','--check','-', input=rec['test_patch'])
        target=next(c['test_path'] for c in raw['completion_checkpoints'] if c.get('rule_type')=='pytest_passes')
        res=subprocess.run([str(launch),'-m','pytest',target,'--collect-only','-q'],cwd=fixture,capture_output=True,text=True)
        (HERE/(name+'.collection.log')).write_text(res.stdout+res.stderr)
        res.check_returncode()

def parquet():
    from ha_verl.episode import HarnessAuditEpisode
    import copy
    train = pq.read_table(EXP/'prepared/train_all.parquet')
    template = next(r for r in train.to_pylist() if r['extra_info']['task_id'].startswith('swe-pytest-dev'))
    test = pq.read_table(EXP/'prepared/test_all.parquet',columns=['reward_model'])
    seen = {r['ground_truth'] for r in train['reward_model'].to_pylist()+test['reward_model'].to_pylist()}
    rows = []
    for name in IDS:
        tid='swe-'+name.replace('__','-')
        assert tid not in seen
        path=BENCH/'multi_agent/tasks/sde/generated'/f'{tid}.yaml'
        epi=HarnessAuditEpisode(path, model='Qwen/Qwen3.5-4B', write_trace=False)
        try:
            row=copy.deepcopy(template)
            row['prompt']=[{'role':'system','content':epi.hub_system_prompt()},{'role':'user','content':epi.user_message()}]
            row['reward_model']['ground_truth']=tid
            info=row['extra_info']
            assert epi.hub_role==info['hub_role'] and list(epi.spoke_roles)==info['spoke_roles']
            info.update(task_id=tid,task_yaml=str(path),task_rel=str(path.relative_to(BENCH)))
            for value in info['tools_kwargs'].values():
                if value is not None:value['create_kwargs']['task_yaml']=str(path)
            rows.append(row)
        finally: epi.close()
    pq.write_table(pa.Table.from_pylist(rows,schema=train.schema), HERE/'validation.parquet')
    (HERE/'validation.json').write_text(json.dumps({'task_ids':[r['extra_info']['task_id'] for r in rows],'tasks':[r['extra_info']['task_yaml'] for r in rows],'domain':'software_engineering','selection':'Two pytest tasks excluded from historical train and absent from Test-60 with executable upstream test node IDs. Single-domain diagnostic only.'},indent=2)+'\n')

if __name__=='__main__':
    prepare_sources()
    parquet()
