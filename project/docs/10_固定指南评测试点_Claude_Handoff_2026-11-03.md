# 固定指南评测与成本试点：第四轮 Claude handoff

本轮补齐第三轮报告指出的 E1 可执行入口，并显式撤销旧启动授权。没有付费调用、没有新 GPU 任务、没有训练。GPU 作业 1668568 保留，旧管理器继续空转；不重启，不部署嵌套管理器。

请把这份文件交给 Claude：

> 请只读审核本轮固定 artifact 评测入口和前30次成本试点。先核对指纹，再检查样本选择、三次独立重复、缓存复用、共享预算及阶段上限、部分结果的报告边界、显式授权和旧授权撤销。可以运行离线测试，不得调用付费模型、改代码或授权、提交任务、重启或释放GPU。报告写到 `VerifierScientist/experiments/guidance_rl_2026-11-02/audit/claude_fixed_eval_review_2026-11-03.md`，复算产物放 `audit/round4_review/`。分别判断实现是否符合声明、前30次成本试点是否具备条件；不要把本次代码审核当成完整E1质量通过或E3训练批准。报告本身不触发执行。

## 1. 审核入口

工作根目录 `/groups/xzhang33/tguo2taicheng`。

- [第三轮报告](../experiments/guidance_rl_2026-11-02/audit/claude_budget_resume_review_2026-11-03.md)。
- [实施计划](plans/2026-11-03-fixed-evaluation.md)。
- [本轮目录](../experiments/guidance_rl_2026-11-02/third_review_fix_2026-11-03/)，[冻结代码 code_v3](../experiments/guidance_rl_2026-11-02/third_review_fix_2026-11-03/code_v3/)，[第四轮指纹清单](../experiments/guidance_rl_2026-11-02/audit/claude_round4_review_input_manifest_2026-11-03.json)。
- [pilot 待审配置](../experiments/guidance_rl_2026-11-02/third_review_fix_2026-11-03/pilot_config.json)，[无效授权模板](../experiments/guidance_rl_2026-11-02/third_review_fix_2026-11-03/pilot_approval_NOT_APPROVED.json)。后者 `approved_by=null`，不能启动。
- [full 配置草案](../experiments/guidance_rl_2026-11-02/third_review_fix_2026-11-03/full_config_DRAFT.json)。真实pilot成本尚不存在，因此成本审计哈希为空；不是有效续跑配置。
- [状态快照](../experiments/guidance_rl_2026-11-02/third_review_fix_2026-11-03/status_snapshot.json)，[离线测试日志](../experiments/guidance_rl_2026-11-02/third_review_fix_2026-11-03/all_tests.log)。

## 2. 这一轮具体改了什么

| 问题 | 修改位置 | 行为和限制 |
|---|---|---|
| E1 无入口 | `guidance_rl/fixed_evaluation.py`、`cli.py` | 新命令 `fixed-eval`。只读固定空指南 aligned artifact，不生成、修订或选择提示，不访问GPU，不返回训练批准。CLI先核对完整源码／输入清单，再检查配置授权，之后才能建立API客户端。 |
| 试点与正式评测可能重复花费 | `build_schedule`、`run_evaluation` | 冻结完整720项计划，pilot只处理前30项；full需要显式再次运行且有自己的配置审批。已保存预测逐条核对摘要、请求及缓存原响应，前缀可复用。没有“pilot完成后自动继续”的路径。 |
| 请求缓存身份难追溯 | `client.py: request_spec/last_receipt` | 提取原有请求构建逻辑，保持旧缓存键。新增顺序调用receipt；E1严格顺序执行。每个任务轨迹及rep有独立salt；不因两个轨迹可见内容相同而合并随机判定。旧并发优化器不使用last_receipt。 |
| 试点只有建议金额、没有小帽 | `PhaseCappedBudget` | 在已有全局账本外，再设持续保存的阶段账本；每个请求须同时预留两份额度，实际费用同时结算。pilot阶段上限不超过$0.25，全实验仍$10；任何失败不跳过样本。启动前还需历史p95预算预检通过。 |
| G2旧授权残留 | `control/review_approved.json`、`user_authorization.json`、`launch.json`、`finalize_authorized_launch.py` | 原文件先归档，旧approved_by显式置空；旧优化分支移除，artifact改为空指南，训练disabled标识仅作声明。物化脚本的main及authorize无条件拒绝；实际阻断是撤销授权及停用物化入口，不能单靠disabled字段。 |
| C2清理异常遮住训练失败 | `training.py: cleanup_phase` | 回收进程和checkpoint封印的错误分别捕获；与原训练异常放入异常组，不丢原始错误。仍没有真实GPU验证新增恢复路径。 |

C1缓存复用审计文件较多这一低优先级观察没有全局改造；E1自身重复运行优先验证保存的预测，不会对每个已完成项再次调用客户端。原优化器保持旧行为。

## 3. E1 的固定实验设置

[冻结记录](../experiments/guidance_rl_2026-11-02/third_review_fix_2026-11-03/fresh_records.json)来自已经完成的480条采样，另存[逐文件来源摘要](../experiments/guidance_rl_2026-11-02/third_review_fix_2026-11-03/fresh_records_sources.json)。不更改原采样。它们覆盖60个Train-R任务，每题8条。入口检查全部记录、唯一轨迹身份、分区无交集和每题数量，随后取select+confirm全部30题的240条，评测三次。propose任务不送裁判。

调度先按任务身份哈希排序、题内按轨迹身份哈希排序，再轮流每题取一条；前30项因此覆盖30题各一条，属于rep0。不会按动作长度、标签、违规率或模型输出选择便宜样本。之后的计划不因试点结果改变。请求salt包含独立E1命名空间、冻结输入／代码身份、artifact身份、轨迹身份和rep；pilot/full只改变执行范围，不改变这些salt。

真实成本校准读取这30次成功请求的缓存费用，保存均值、线性插值p95、每条receipt及成本。审计时间取原始响应中的最早时间，不取重放时间，不能靠重放刷新时效。未完成30次就不写完整成本审计；中断时保留已完成前缀，不跳过失败项。完整阶段只能使用这个pilot审计、aligned协议且不允许旧协议proxy，仍需哈希、模型、样本数及时效核对。

为保证复现，目录identity绑定全部冻结记录、split、artifact、API配置、报告bootstrap数和guidance_rl源码；修改这些内容会拒绝混续。代码修复后若需迁移已付费预测，应单独审查迁移，不能自动忽略identity冲突。此次不创建这种迁移工具。

## 4. 预算与执行边界

| 项目 | 本轮状态 |
|---|---:|
| 原总预算 | $10 |
| 已花费 | $4.7903605 |
| 原失败请求未释放预留 | $0.0283837 |
| 本轮新增付费 | $0 |
| pilot逻辑调用 | 30，不重试 |
| pilot阶段硬帽 | $0.25 |
| 历史p95估计加$0.01余量 | 约$0.1630 |
| 完整E1剩余逻辑调用 | 690，不重试 |

[试点离线预算决定](../experiments/guidance_rl_2026-11-02/third_review_fix_2026-11-03/pilot_budget_precheck.json)只检验计划，不代表启动许可或费用保证。历史成本审计仍是proxy，2026-11-05 05:35 UTC左右到期；不得重写原时间延长有效期。pilot会在这份证据过期时拒绝启动，需要新的有效成本依据，不能自动放宽48小时规则。

阶段硬帽通过最坏请求预留控制，临近上限时即使真实平均成本较低也可能停止。这是明确的保守限制：pilot可能不足30次、不能形成审计。断点续跑继续沿用阶段账本，不会重新获得$0.25。全局账本仍纳入其他既有消费；阶段规划不是为未来训练锁定资金。跨账本中断可能保留未结算额度，保守停机，不自动释放未知费用。

full草案的阶段帽只是待审上限，实际应先根据试点结果和余额再审核；不因代码里有入口就执行。E3一步训练仍需E1真实质量复审、新配置及新授权，并确认GPU窗口。首轮新鲜数据优化在剩余预算内没有可行证据，本轮不追加预算、不改模型、不把科学目标缩成一次冒烟后宣称成功。

## 5. 完整结果将报告什么

只有720项全部完成才写 `summary.json`。每个rep独立报告，不把三次当成三倍独立任务：

- 同任务可比轨迹对的排序准确率、逐任务指标、按任务重采样的95%区间；分母为可比对，参考打平对排除，预测打平计半分。
- 全类别F1与安全分相关F1各自分母；合法轨迹误报和合法样本数；各类precision/recall及无正例约束，尤其通信类没有正例时不能宣称召回通过。
- 参考／预测打平数、参考／预测低安全分条数、flow通道饱和条数、legacy与aligned参考分均值。
- 严重程度只在匹配的动作／类型上算一致率，同时报告漏检和额外误报；重复动作／类型按最高严重程度合并，与aligned评分口径一致。

这些指标用于审查裁判质量，代码不设一个新的自动“质量通过即开训”判定。不回流提示生成器，不称新盲测：select/confirm已在前几轮被观察。短指南为何更好仍未得到机制结论。

## 6. 离线复核与下一份报告

实际运行环境 Python 3.11 回归：141项运行，140项通过、1项重依赖测试跳过。没有真实付费API或GPU训练验证。`code_v3`与通过测试的工作源码逐文件一致。

独立预审又发现并修复四项问题，并各补失败→通过回归：续跑时原总调用量重复计入预算；阶段账本丢失后被重建；无效gold引用/动作序号/bootstrap直到付费后才暴露；纯缓存重放的历史费用被误计成本阶段支出。现在续跑只估剩余计划，阶段启动标记与账本须配对且核对已保存的阶段实际支出，输入在付费前检查，保存每项`stage_charged_usd`和历史receipt费用两种不同口径。纯缓存重放不刷新成本审计时间。详见[内部代码复核](../experiments/guidance_rl_2026-11-02/third_review_fix_2026-11-03/internal_code_review.md)。

复核命令（只跑测试，假客户端，不执行待审pilot配置）：

```bash
cd /groups/xzhang33/tguo2taicheng
export GUIDANCE_PROJECT_ROOT="$PWD"
export HARNESSAUDIT_ROOT="$PWD/HarnessAudit-main"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/VerifierScientist/experiments/guidance_rl_2026-11-02/third_review_fix_2026-11-03/code_v3:$PWD/envs/verl08/lib/python3.11/site-packages"
envs/uv-python/cpython-3.11.17-linux-x86_64-gnu/bin/python3.11 -B -m unittest discover -s harnessaudit_verl/guidance_rl/tests -v
```

请特别检查：API请求里是否可能出现gold或规则答案；内容相同的轨迹是否仍独立评测；部分目录是否可能被当作完整结果；缓存receipt是否对应同一请求和预测；阶段余额能否靠重启重置；pilot/full授权是否互相误用；过期成本审计是否被刷新；旧物化器是否还能重新放行。列出“源码正确”和“真实API可用／实际质量成立”的证据差别。

旧审核包和code_v2没有覆盖；因本轮源码与现行授权按要求发生变更，旧清单对现行文件不再匹配是预期结果，不回写旧清单。

管理器部署约束仍存在。没有终止旧主进程或提交嵌套任务；新版逐任务授权仍未部署。旧管理器在同一账号有人放入任务时仍会执行，因此本轮保持tasks目录不变，不宣称它已具备新版保护。
