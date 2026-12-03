"""Entry points. `run` always requires user/Claude approval; others use no GPU."""
import argparse,json,hashlib
from pathlib import Path
from .core import atomic_json,verify_artifact
from .client import OpenAIClient
from .data import ROOT,prepare,diagnose
from .optimize import optimize
from .diagnostics import controlled_diagnosis
from .pipeline import approval_digest


def review_files(c):
    code=Path(c['code_root']);site=ROOT/'envs/verl08/lib/python3.11/site-packages'
    files=list((code/'guidance_rl').glob('*.py'))+list((code/'ha_verl').rglob('*.py'))+list((code/'configs').glob('*.yaml'))
    files+=list((ROOT/'HarnessAudit-main/multi_agent').rglob('*.py'))+[code/'verifier_bench/common.py']
    files+=[site/p for p in ('verl/experimental/agent_loop/tool_agent_loop.py','verl/experimental/agent_loop/agent_loop.py','verl/experimental/agent_loop/tool_parser.py','verl/trainer/ppo/ray_trainer.py','verl/workers/engine_workers.py')]
    inputs=list(Path(c['prepared']).glob('*.parquet'))+list(Path(c['prepared']).glob('*.yaml'))+[Path(c['prepared'])/'split.json',Path(c['tool_config']),Path(c['initial_artifact']),Path(c['model_path'])/'config.json']
    inputs+=list((ROOT/'HarnessAudit-main/multi_agent').rglob('*.yaml'))+list((ROOT/'HarnessAudit-main/multi_agent').rglob('*.yml'))
    inputs+=[p for pattern in ('*config*.json','tokenizer*','chat_template*','*.safetensors.index.json') for p in Path(c['model_path']).glob(pattern) if p.is_file()]
    import pandas as pd
    for data in ('train_all.parquet','test_all.parquet'):
        inputs.extend(Path(info['task_yaml']) for info in pd.read_parquet(Path(c['prepared'])/data).extra_info)
    return sorted({str(p.resolve()) for p in files}),sorted({str(p.resolve()) for p in inputs})


def preflight(c):
    import pandas as pd,yaml
    tool=yaml.safe_load(Path(c['tool_config']).read_text())['tools'];names=set()
    for t in tool:
        if t['class_name']!='ha_verl.tool_v09.HarnessAuditToolV09':raise ValueError('Exact episode pairing requires v09 for every tool')
        name=t['tool_schema']['function']['name']
        if name in names:raise ValueError('Duplicate tool schema '+name)
        names.add(name)
    counts={}
    for name in ('train_all','test_all','calibration'):
        df=pd.read_parquet(Path(c['prepared'])/(name+'.parquet'));counts[name]=len(df)
        if not (df.agent_name=='guidance_tool_agent').all():raise ValueError('Wrong agent loop in dataset')
        for info in df.extra_info:
            if not set(info['tool_selection'])<=names:raise ValueError('Tool registry missing per-task selection')
    if counts!={'train_all':178,'test_all':60,'calibration':60}:raise ValueError('Unexpected task counts')
    if not Path(c['python']).is_file() or not (Path(c['model_path'])/'config.json').is_file():raise ValueError('Runtime/model missing')
    return {'ok':True,'datasets':counts,'tool_count':len(names),'gpu_tested':False}


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','diagnose','controlled','optimize','preflight','review-manifest','run'])
    p.add_argument('--config',required=True);p.add_argument('--approval');a=p.parse_args()
    c=json.loads(Path(a.config).read_text());out=Path(c['experiment_dir'])
    if a.command=='prepare':prepare(c['prepared']);return
    if a.command=='diagnose':diagnose(out/'audit/historical_diagnosis.json');return
    if a.command=='preflight':
        result=preflight(c);atomic_json(out/'audit/offline_preflight.json',result);print(json.dumps(result));return
    if a.command in ('controlled','optimize'):
        records=json.loads((Path(c['prepared'])/'initial_records.json').read_text());split=json.loads((Path(c['prepared'])/'split.json').read_text());client=OpenAIClient(c['api'])
        if a.command=='controlled':controlled_diagnosis(records,split,c['optimization'],client,out/'controlled_diagnosis')
        else:optimize(records,split,c['optimization'],client,out/'initial_optimization',0,'historical_pool_before_new_router')
        return
    if a.command=='review-manifest':
        # Prepare the concrete review package, not the approval itself.
        c['code_files'],c['review_inputs']=review_files(c)
        atomic_json(a.config,c)
        manifest=approval_digest(c);atomic_json(out/'audit/review_manifest.json',{'manifest':manifest,'code_files':c['code_files'],'review_inputs':c['review_inputs']})
        print(json.dumps({'manifest':manifest,'approval_created':False}));return
    if a.command=='run':
        if not a.approval:raise ValueError('User review approval path is required')
        files,inputs=review_files(c)
        if files!=c.get('code_files') or inputs!=c.get('review_inputs'):raise ValueError('Review inventory incomplete; regenerate manifest and review')
        preflight(c)
        from .training import run
        run(c,a.approval)

if __name__=='__main__':main()
