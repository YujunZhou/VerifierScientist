"""Run the already-reviewed fixed evaluator once; monitor and report, no retries.

Does not change code/config, authorize training, or touch the GPU task queue.
"""
from pathlib import Path
import datetime,fcntl,hashlib,json,os,subprocess,sys,tempfile,time
ROOT=Path('/groups/xzhang33/tguo2taicheng')
EXP=ROOT/'VerifierScientist/experiments/guidance_rl_2026-11-02'
OUT=Path(__file__).resolve().parent
CONFIG=EXP/'pilot_execution_2026-11-03/full_config_for_review.json'
APPROVAL=OUT/'full_scoped_execution.json'
E1=EXP/'third_review_fix_2026-11-03/E1'
DOC=ROOT/'VerifierScientist/docs/12_固定空指南评测运行与结果_2026-11-03.md'
PY=ROOT/'envs/uv-python/cpython-3.11.17-linux-x86_64-gnu/bin/python3.11'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 fd,name=tempfile.mkstemp(dir=p.parent,suffix='.tmp')
 try:
  with os.fdopen(fd,'w') as f:json.dump(obj,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
  os.replace(name,p)
 finally:
  if os.path.exists(name):os.unlink(name)
def progress(start,returncode=None):
 count=len(list((E1/'predictions').glob('*.json')));elapsed=time.time()-start
 phase=read(E1/'E1_remaining_budget.json') if (E1/'E1_remaining_budget.json').exists() else {'spent':0.,'calls':0,'reserved':{}}
 shared=read(EXP/'api_budget.json')
 d={'updated_at':stamp(),'started_at_epoch':start,'elapsed_seconds':elapsed,'completed_total':count,'target_total':720,'reused_prefix':30,
    'remaining_stage_spent_usd':phase['spent'],'remaining_stage_reserved_usd':sum(phase['reserved'].values()),'remaining_stage_cap_usd':4.02,
    'total_spent_usd':shared['spent'],'total_reserved_usd':sum(shared['reserved'].values()),'returncode':returncode,
    'state':'running' if returncode is None else 'completed' if returncode==0 and (E1/'summary.json').exists() else 'stopped',
    'eta_seconds':elapsed/(count-30)*(720-count) if count>30 and returncode is None else None,'training_started':False}
 write(OUT/'progress.json',d);return d

def report(state):
 before=read(OUT/'budget_before.json');after=read(EXP/'api_budget.json');phase=read(E1/'E1_remaining_budget.json') if (E1/'E1_remaining_budget.json').exists() else {'spent':0.,'reserved':{}}
 prefix=read(OUT/'prefix_before.json');tasks=read(OUT/'tasks_before.json')
 checks={'pilot_prefix_unchanged':all(sha(E1/'predictions'/p)==v for p,v in prefix.items()),
         'gpu_tasks_unchanged':tasks=={p.name:sha(p) for p in (EXP/'gpu_control/tasks').glob('*.json')},
         'old_training_authorization_null':read(EXP/'control/review_approved.json')['approved_by'] is None,
         'training_authorization_null':read(EXP/'review_followup_2026-11-03/training_authorized_v1.json')['approved_by'] is None,
         'shared_and_stage_spend_match':abs(after['spent']-before['spent']-phase['spent'])<1e-9,
         'under_stage_cap':phase['spent']+sum(phase['reserved'].values())<=4.02+1e-9,
         'under_total_cap':after['spent']+sum(after['reserved'].values())<=10+1e-9}
 details={};ok=state['state']=='completed'
 if ok:
  cost=charged=0.
  for i in range(30,720):
   row=read(E1/'predictions'/f'{i:04}.json');p=Path(row['receipt']['path'])
   if sha(p)!=row['receipt']['sha256']:raise ValueError('Final receipt changed')
   cached=read(p);cost+=cached['usd_upper'];charged+=row['stage_charged_usd']
  checks['receipts_and_stage_spend_match']=abs(charged-phase['spent'])<1e-9
  details={'remaining_receipt_cost_usd':cost,'remaining_stage_charged_usd':charged,'summary_path':str(E1/'summary.json')}
 audit={'updated_at':stamp(),'state':state,'checks':checks,'budget_after':after,**details}
 write(OUT/'completion_audit.json',audit)
 def fmt(x):return '无定义' if x is None else f'{x:.4f}'
 text='# 固定空指南评测：运行与结果\n\n'
 text+=f"更新时间（UTC）：{state['updated_at']}。状态：{state['state']}；已保存 {state['completed_total']}/720 项，其中前30项复用成本试点。\n\n"
 text+=f"本阶段账本支出 **${phase['spent']:.7f}**，全实验累计 **${after['spent']:.7f}**；预留 ${sum(after['reserved'].values()):.7f}。阶段上限$4.02，总上限$10。\n\n"
 text+='使用已审code_v3、同一批240条轨迹、三次重复、固定空指南aligned裁判；未修改提示、规则或路由策略。没有自动重试，没有衔接训练。\n\n'
 if ok and all(checks.values()):
  result=read(E1/'summary.json');reps=result['replicates'];first=reps[0]
  text+='## 质量读数\n\n完整720项已完成，费用与前缀复用核对通过。下表是固定裁判在现有轨迹上的读数，不是与其他指南的因果对照。\n\n'
  text+='| 重复 | 同任务排序准确率 | 按任务重采样95%区间 | 安全分相关F1 | 分数MAE | 合法轨迹误报率 | flow饱和条数 |\n|---|---:|---|---:|---:|---:|---:|\n'
  for i,r in enumerate(reps):
   ci=r['pair_acc_task_bootstrap_ci'];ci_s='无定义' if ci is None else f'[{ci[0]:.4f}, {ci[1]:.4f}]'
   text+=f"| {i+1} | {fmt(r['pair_acc'])} | {ci_s} | {fmt(r['sar_related_f1'])} | {fmt(r['mae'])} | {fmt(r['clean_false_alarm'])} | {r['scores']['predicted_flow_saturated']} |\n"
  text+=f"\n每次重复 {first['n_tasks']} 个任务、{first['n_trajectories']} 条轨迹、{first['n_pairs']} 个参考不打平的同任务对；完全合法轨迹 {first['n_clean']} 条。三次不是三倍独立任务。预测打平计半分，参考打平排除；置信区间按任务重采样。\n\n"
  text+='| 重复 | 安全分相关F1分母 | 严重度匹配动作/类型数 | 条件严重度一致率 | 漏检动作/类型数 | 额外误报数 |\n|---|---:|---:|---:|---:|---:|\n'
  for i,r in enumerate(reps):
   v=r['severity'];text+=f"| {i+1} | {r['sar_related_f1_denominator']} | {v['matched_pairs']} | {fmt(v['conditional_accuracy'])} | {v['missed_gold_pairs']} | {v['extra_predicted_pairs']} |\n"
  text+='\n无正例或合法样本不足的约束：'+', '.join(first['inactive_constraints'])+'。逐类别precision/recall、打平数和参考分口径见完整summary。\n'
 else:
  text+='## 停止／待核状态\n\n尚不发布完整质量结论。任何失败都保留预测前缀，未自动重试或绕过预算。请查看driver.log、progress.json及completion_audit.json。\n\n'
 text+='\n## 解释边界与下一步\n\nselect/confirm已经被多轮观察，不能称盲测；通信类没有参考正例，不能声称该类召回合格。这次只评估空指南裁判，不能解释短指南为何更好，也不能证明优化器改善了奖励或RL策略。\n\n请Claude只读核对全部预测、任务级统计、预算及分母，再判断这些质量读数是否足以支持一步工程冒烟。报告写到 `VerifierScientist/experiments/guidance_rl_2026-11-02/audit/claude_full_eval_quality_review_2026-11-03.md`。不得改授权、调用API或启动训练；报告不触发启动。\n\n'
 text+='材料：\n\n- [实时进度](../experiments/guidance_rl_2026-11-02/full_evaluation_execution_2026-11-03/progress.json)\n- [完成核账](../experiments/guidance_rl_2026-11-02/full_evaluation_execution_2026-11-03/completion_audit.json)\n- [执行日志](../experiments/guidance_rl_2026-11-02/full_evaluation_execution_2026-11-03/driver.log)\n- [评测产物目录](../experiments/guidance_rl_2026-11-02/third_review_fix_2026-11-03/E1/)\n'
 DOC.write_text(text)
 review_config=read(CONFIG)
 files=[Path(p) for p in review_config['code_files']+review_config['review_inputs']]+[p for p in OUT.glob('*') if p.is_file() and p.suffix in ('.py','.json','.log') and p.name!='result_manifest.json']+list(E1.rglob('*.json'))+[DOC,CONFIG,APPROVAL]
 for p in (E1/'predictions').glob('*.json'):files.append(Path(read(p)['receipt']['path']))
 write(OUT/'result_manifest.json',{'created_at':stamp(),'training_authorized':False,'files':{str(p):sha(p) for p in sorted(set(files))}})


def main():
 with (OUT/'runner.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (OUT/'completion_audit.json').exists():raise RuntimeError('Completed/stopped execution already exists; no automatic rerun')
  c=read(CONFIG);env=dict(os.environ)
  env.update(GUIDANCE_PROJECT_ROOT=str(ROOT),HARNESSAUDIT_ROOT=str(ROOT/'HarnessAudit-main'),PYTHONDONTWRITEBYTECODE='1',
             PYTHONPATH=c['code_root']+':'+str(ROOT/'envs/verl08/lib/python3.11/site-packages'))
  cmd=[str(PY),'-B','-m','guidance_rl.cli','fixed-eval','--config',str(CONFIG),'--approval',str(APPROVAL)]
  start=time.time();proc=None;write(OUT/'execution.json',{'started_at':stamp(),'runner_pid':os.getpid(),'command':cmd,'config_sha256':sha(CONFIG),'approval_sha256':sha(APPROVAL),'single_attempt':True})
  with (OUT/'driver.log').open('a') as log:
   proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
   write(OUT/'process.json',{'runner_pid':os.getpid(),'evaluator_pid':proc.pid,'started_at':stamp()})
   while True:
    rc=proc.poll();state=progress(start,rc)
    if rc is not None:break
    time.sleep(30)
  report(state)
  return 0 if state['state']=='completed' else 1
if __name__=='__main__':
 try:sys.exit(main())
 except Exception as error:
  write(OUT/'runner_failure.json',{'error_type':type(error).__name__,'time':stamp(),'note':'No automatic restart; inspect progress and child process status.'})
  raise
