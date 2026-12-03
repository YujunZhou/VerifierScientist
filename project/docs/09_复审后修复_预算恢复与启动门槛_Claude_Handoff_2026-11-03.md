# 复审后修复：预算、恢复与启动门槛（Claude 第三轮 handoff）

这是待审交接，不是启动批准。上一轮 [复审报告](../experiments/guidance_rl_2026-11-02/audit/claude_postfix_review_2026-11-03.md)否决七步提案，只对满足前置条件的一步冒烟给出研究建议。用户没有恢复自动训练授权，本轮也没有执行付费评测或策略更新。

请将本文直接交给 Claude：

> 请只读复核本轮离线修复，优先检查反馈来源、阶段预算、有界重试、checkpoint 内容绑定和逐任务授权。分别判断“实现是否符合声明”“下一次付费评测是否具备条件”“一步冒烟是否具备条件”。沿用上一轮研究结论的证据边界，不因代码通过测试就批准研究主张。不得改代码、改授权、提交／取消作业、调用付费模型或启动训练。保留 GPU。报告请写到 `VerifierScientist/experiments/guidance_rl_2026-11-02/audit/claude_budget_resume_review_2026-11-03.md`；新增复算产物放同级 `round3_review/`，不要覆盖原结果。报告本身不触发启动。

## 1. 当前约束与审核材料

工作根目录 `/groups/xzhang33/tguo2taicheng`。本轮目录为 [second_review_fix_2026-11-03](../experiments/guidance_rl_2026-11-02/second_review_fix_2026-11-03/)。

- 审核代码：[code_v2](../experiments/guidance_rl_2026-11-02/second_review_fix_2026-11-03/code_v2/)，与当前工作源码对应；旧 `training_code_v1`、旧审核包和实验原始文件不覆盖。
- 审核输入：[第三轮指纹清单](../experiments/guidance_rl_2026-11-02/audit/claude_round3_review_input_manifest_2026-11-03.json)。它只供审核，不含有效启动授权。
- 实施计划：[plan.md](../experiments/guidance_rl_2026-11-02/second_review_fix_2026-11-03/plan.md)；提案：[next_experiments_proposal.json](../experiments/guidance_rl_2026-11-02/second_review_fix_2026-11-03/next_experiments_proposal.json)。提案不是可直接运行的训练配置。
- 运行快照：[status_snapshot.json](../experiments/guidance_rl_2026-11-02/second_review_fix_2026-11-03/status_snapshot.json)。采样进度会继续变化，以时间戳为准。

原 GPU 作业 1668568 保留。009 仍只执行 echo，`training_authorized_v1.json` 的 `approved_by` 仍为 null；没有新增可执行队列任务。当前运行的是此前的免费校准代码，`val_only=True`，不调用外部付费 judge，不更新 Router。不得把训练框架日志里的总步数设置当成真实策略更新。

## 2. 本轮实际改动

| 复审问题 | 修改位置（均在 code_v2/guidance_rl） | 行为与证据边界 |
|---|---|---|
| N1 修订规则与错误来源错位 | `optimize.py`、`tests/test_feedback_identity.py` | 新生成 seed 时，用该 seed 的提出集预测产生反馈；不重生成时才使用现任。保存来源 artifact、文字／规则摘要、完整预测和记录身份。双基线 gate 未改。aligned 的 identity 与 salt 加入 `artifact_matched_v1`，旧未完成目录明确拒绝混续；legacy identity/salt 保留。仅通过离线假客户端验证，尚无新模型效果证据 |
| #15 瞬时连接错误中断 | `client.py`、`tests/test_client_retry.py` | `max_transport_retries` 默认零，显式可设一次；只重试连接错误／超时，SDK 自动重试为零。每次先独立预留；未知用量按最坏费用记入预算占用。非法结构、认证、额度、预算错误不重试；非法动作序号仍由 judge 验证直接拒绝。保留旧缓存键，记录源码指纹、尝试策略及旧缓存复用 |
| N3 启动后才发现无钱 | `phase_budget.py`、`training.py`、`tests/test_phase_budget.py` | 启动模型前检查完整显式计划，每个付费阶段前再读实时账本。成本审计必须有哈希、样本数、模型覆盖、时间与协议；旧协议成本必须明确标记 proxy。预算不足或缺失信息时写拒绝记录并抛错，不改采样量、不降低门槛 |
| N4 崩溃后不能明确续跑 | `training.py`、`tests/test_training_resume.py` | 支持显式 `resume_from`，只接受本运行目录中完整三 rank checkpoint，绑定来源、模型、数据、协议、artifact 与内容摘要；不能覆盖更高 step，不自动选择 latest。当前审批必须重新生成，旧 source manifest 不必等于包含恢复参数的新 manifest。缺失内容绑定的旧 checkpoint 不能自动补签背书 |
| N2 管理器执行任意新任务 | `allocation.py`、`tests/test_task_approval.py` | 新版执行每个任务前验证 job、操作类别、命令／环境与输入指纹及独立批准，训练 hold 优先；拒绝任务留证据，不启动进程。还补上 KeyboardInterrupt／终止信号的所属进程组清理。该新版尚未替换运行中的旧管理器，见下一节 |
| 新输入未列入审批清单 | `cli.py` | 加入成本审计、恢复 artifact、source identity 和 checkpoint 内容绑定文件，防止审核对象与恢复对象脱节 |

预算预检只做计划判断，**不是资金预留锁，也不是价格上界保证**。实际硬帽仍由共享 API 账本逐请求控制。p95 是历史分位数，不能保证下一批调用都低于它；并行其他消费也可能改变余额。未知用量按上界结算是保守预算记账，不等于已确认的真实账单。

恢复会校验明确指定的 checkpoint 并继续剩余更新；它不是无人值守的自动恢复。校验采取保守策略，快照路径迁移或训练设置变化会拒绝恢复，需要单独审核，不自动转换旧 checkpoint。内容摘要验证保存后字节未变，不能替代实际反序列化及恢复运行。单独“加载 checkpoint、零更新”的 restore-only 模式未增加。一步冒烟能验证 backward 与保存，不能仅凭文件存在宣称真实恢复已通过。

## 3. 治理与部署：哪些还没应用到运行进程

运行中的旧管理器已经加载旧 Python 代码；修改磁盘源码不会让它自动获得新门槛。为保留当前 GPU 和采样，本轮没有重启、替换或取消它。当前实际阻断仍是 009 空操作、训练授权撤销，以及不新增任务。

我尝试将 tasks 目录及 JSON 文件设为只读，但同 UID 的实际写入探针仍成功。已恢复原模式并保存 [验证记录](../experiments/guidance_rl_2026-11-02/second_review_fix_2026-11-03/task_directory_lock.json)。**不能把 chmod 当成已生效的保护，也不能说新版逐任务授权已经部署。** 后续如要切换管理器，需要单独审查如何保留分配并停用旧执行循环；不在本轮自动进行。

新版授权是对审核过的命令和输入做完整性检查，不是针对拥有同一账号写权限的恶意操作者的沙箱。任务类别需要审核者根据实际 argv 判断，不能只相信一个自报的 `operation=calibration` 字段。

## 4. 用真实缓存复核预算，不能把均价估计当保证

从成功缓存中按“裁判模型为 gpt-6-luna、额外 guidance 为空”选出全部二百四十次调用；不按结果或标签挑选。每条缓存路径、哈希、成本均保存在 [历史成本审计](../experiments/guidance_rl_2026-11-02/second_review_fix_2026-11-03/historical_empty_judge_cost_audit.json)。这是旧协议和旧轨迹的成本代理，不是新 aligned 裁判的实测价格。

| 项目 | 离线读数／规划值 |
|---|---:|
| 历史空指南平均单次成本 | $0.0021883 |
| 历史空指南单次成本 p95 | $0.005100105 |
| 当前已花费 | $4.7903605 |
| 旧失败请求保守预留 | $0.0283837 |
| 十美元总帽下可用 | 约 $5.1813 |
| E1：720 次，不重试，按 p95 | 约 $3.6721 |
| E3：192 次，最多各尝试两次，按 p95 | 约 $1.9584 |

加上每阶段一角钱余量，完整 E1+E3 的保守规划超过余额；实际 [预算预检结果](../experiments/guidance_rl_2026-11-02/second_review_fix_2026-11-03/E1_E3_budget_decision.json)为拒绝。上一轮审核按均价估出的区间不是算错，而是使用了不同风险假设；不能因此声称 E1 加一步训练必定有足够预算。也不能用这个保守拒绝反过来证明实际一定会超支。

待审选项是先固定 E1 的完整样本与调用顺序，把其中前约三十次作为小额成本校准，计入同一套七百二十次并缓存复用，再审核新的实际成本；不能事后按标签或完成速度换样本。这个选项只写在提案中，**没有实现付费执行器，也没有运行**。部分成本校准不构成完整质量实验，更不能自动批准训练。不得自动加预算、改模型或删样本来让检查通过。

## 5. 研究证据仍缺什么

保持上一轮主要判断：短指南为何更好尚未解释；新 aligned 空指南裁判没有真实质量评测；代码标签干预没有证明整体可靠性提高。

复审文字中两点需要精确表达：短／详细 F1 约 0.53708 与 0.53761，是接近而非数学上完全相同；改码后三次重复仍有 0／0／2 个双重编码动作，不能说全部消除。通信误报转成泄露误报、重复扣罚减少都是已观察到的变化，但它们各自对排序变化贡献多少，还需要反事实分解，不能把一种机制当成唯一已证实原因。提出集与此前确认集不同，跨集合没有重现差距也不能直接证明原差距必然不存在。

后续建议仍是：先完成并验证所有四百八十条新鲜轨迹，再在固定 select+confirm 三十个任务、每题八条上做三次 aligned 空指南评分；报告同任务排序、SAR 相关 F1、合法误报、各类召回与无正例约束、平局及饱和、严重程度判定。严重程度一致率需注明只在检出匹配的动作／类型上条件计算，并同时报告漏检，不能靠忽略漏检制造高准确率。

E1 会再次观察已经使用过的确认任务，不能将它包装成新的盲测；其诊断错误不应再反馈给提示生成器。本轮不关掉任何违规通道，也不修改 benchmark 原规则来使指标变好。V-OR 不进入原安全分的局限保留并披露。

仅在质量证据、预算和重新审核满足条件后，才讨论 `final_step=1, optimize_at_final=False` 的一步工程冒烟。一步不是方法效果实验，也不能替代完整对照臂。七步提案继续撤回，不用“无指南基线”绕过研究准入。

## 6. 测试与审核输出要求

最终冻结版本复测：125 项运行，124 项通过、1 项重依赖测试默认跳过；[冻结版本日志](../experiments/guidance_rl_2026-11-02/second_review_fix_2026-11-03/frozen_tests.log)。本轮测试日志：[all_tests.log](../experiments/guidance_rl_2026-11-02/second_review_fix_2026-11-03/all_tests.log)。最终数量以日志末尾为准；默认跳过真实 veRL 组件测试，它在上一轮已单独执行，但不能当成本轮所有新增运行路径的实际 GPU 验证。新增预算、反馈、重试、授权、恢复测试均为离线测试，没有用付费 API 或真实训练作业验证新代码。

建议先校验本轮指纹，再从冻结版本导入模块、在项目测试目录发现测试（部分测试依赖原目录布局）：

```bash
cd /groups/xzhang33/tguo2taicheng
export GUIDANCE_PROJECT_ROOT="$PWD"
export HARNESSAUDIT_ROOT="$PWD/HarnessAudit-main"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/VerifierScientist/experiments/guidance_rl_2026-11-02/second_review_fix_2026-11-03/code_v2"
python3 -B -m unittest discover -s harnessaudit_verl/guidance_rl/tests -v
```

重点审查：反馈 artifact 是否和实际被修改规则完全一致；旧 partial 是否明确拒绝混用；每次重试是否独立保守计费；恢复 checkpoint 内容改变是否被拒绝；恢复后的剩余步数与数据／artifact 身份是否正确；多模型优化成本是否被覆盖；阶段预检与真实硬帽是否被混淆；任务授权缺失／撤销／篡改／中断是否可能留下可继续运行的任务。

请输出：①原问题逐项已解决／部分解决／未解决；②新增缺陷的具体行号与最小复现；③E1 的最低条件及预算不确定性；④仅一步冒烟的最低条件。区分源码修复、部署状态、离线测试、真实 GPU 证据和科学结论。审核可提出修改建议，但不得写批准文件或执行提案。
