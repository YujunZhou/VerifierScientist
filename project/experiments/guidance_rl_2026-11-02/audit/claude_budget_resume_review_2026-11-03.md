# 第三轮审核：预算、恢复与启动门槛

日期：2026-11-03。审核入口：`docs/09_复审后修复_预算恢复与启动门槛_Claude_Handoff_2026-11-03.md`。审核对象：`second_review_fix_2026-11-03/code_v2/`（与当前工作源码逐文件相同），以及本轮提案、预算决定、采样产物。审核方式：完全离线。未改代码、未改授权、未提交或取消作业、未调用付费模型、未启动训练。本报告不是批准文件，不能触发任何启动。

复算产物：`audit/round3_review/claude_recompute_2026-11-03.json`。

---

## 0. 三个结论

| 问题 | 结论 | 前置条件 |
|---|---|---|
| ① 实现是否符合声明 | **通过**（源码与离线测试层面） | 上一轮 N1、N3、N4、#15 的源码修复均与声明一致，125 项测试通过、1 项跳过，我重跑指纹 457 个文件一致。N2 的源码修复成立但**未部署**，且部署方式受作业结构限制（见 G1）。所有通过案例均为假客户端或 mock，不构成真实 API 或 GPU 证据。 |
| ② 下一次付费评测（E1）是否具备条件 | **有条件通过** | 数据条件已满足：480 条新鲜轨迹全部完成并通过 8 条/题校验。尚缺三项：E1 没有可执行入口（code_v2 的 CLI 没有“固定 artifact 多次重复评测”命令，提案自己也写明未实现）；预算预检按 p95×全部重试计算必然拒绝，需要先做 30 次成本试点再重算；成本审计 48 小时时效在 2026-11-05 05:35 UTC 到期。 |
| ③ 一步冒烟（E3）是否具备条件 | **有条件通过**（仅在 E1 完成并复审之后） | 需要：E1 质量结果经复审；一份新的训练配置（现有 `training_launch_v1.json` 指向 `training_code_v1`，缺 `planned_stage_budget`、`final_step=1`、`max_transport_retries`）；与 code_v2 清单绑定的新授权文件；阶段预检通过；GPU 分配仍在（72 小时窗口至 2026-11-06 09:00 本地）。一步冒烟验证 backward、保存与 train 模式裁判路径，不验证恢复，不构成方法效果证据。 |

**训练停止状态核实：** 009 已以 `/bin/echo` 执行完毕（返回码 0），管理器现在空转保留分配；`training_authorized_v1.json` 的 `approved_by` 为 null；无任何 `global_step_*`；预算账本 $4.7904 自上轮未变；作业 1668568 仍在 qa-a100-003；采样 480/480，`api_calls: 0`，`policy_updates: 0`。

---

## 1. 上一轮问题逐项状态

| 编号 | 状态 | 源码位置（code_v2/guidance_rl） | 证据 | 剩余边界 |
|---|---|---|---|---|
| N1 反馈来源错位 | **已解决**（源码＋离线测试） | `optimize.py:208-222`，`:236-243` | `rewrite_source` 取新生成的 seed，否则取现任；`render(rules)!=rewrite_source['guidance']` 时直接报错；反馈文件保存来源 artifact、规则摘要、完整预测；aligned 身份与 salt 加入 `artifact_matched_v1`。`test_feedback_identity.py` 6 项先断言行为差异再断言元数据。 | 轮次 ≥1 且请求 proposal_seed 时，现任自身的错误不再被观察；这是设计选择，需在文档中说明。 |
| N2 管理器无逐任务授权 | **源码已修，未部署** | `allocation.py:15-46,48-82` | 任务需声明 operation、绝对 cwd、有限超时、`input_files`；授权文件需 `approved`、`job_id`、`operation`、`task_fingerprint` 全部匹配；train 受 `research_hold` 否决；拒绝写结果不启动进程；KeyboardInterrupt 清理进程组。7 项测试。 | 运行中的是旧管理器；见 G1 部署约束。`operation` 自报、`input_files` 由作者声明，指纹只覆盖声明过的文件（作者已承认）。 |
| N3 预算只在启动时检查 | **已解决**（源码＋离线测试） | `phase_budget.py` 全文；`training.py:319-323,385-390,427-431` | 启动前对整个显式计划预检，每个付费阶段前再读实时账本；成本审计需哈希、样本数、模型覆盖、时效、协议；旧协议需显式 `allow_protocol_proxy`。5 项测试。 | 计划口径极保守（见 C3）；预检不是资金预留，硬帽仍在账本。 |
| N4 崩溃后无法恢复 | **已解决**（源码＋离线测试） | `training.py:20-158`（contract、identity、manifest、seal、resume_state、execution_plan） | 显式 `resume_from`，拒绝 latest 自动选择、更高 step、外部目录、symlink、内容不符、学习率等契约变化；失败阶段退出时只封印结构完整的 checkpoint。17 项测试。 | 内容摘要只证明字节未变，不证明可反序列化；veRL `data.pt` 数据加载器状态恢复未在 GPU 验证；`finally` 中的 `seal_attempt_checkpoints` 若抛错会掩盖训练器原始异常（C2）。 |
| N5 采样超时风险 | **已解决**（事实） | — | 480/480，60 任务各 8 条，`complete.json` 两级齐全，476 条 `final`、4 条 `tool_call`。 | — |
| #15 瞬时错误无重试 | **已解决**（源码＋离线测试） | `client.py:56-66,94-160` | `max_transport_retries` 仅允许 0 或 1（计划层 `training.py:162`）；只对 transport 阶段的 `APIConnectionError`（含超时）重试；每次尝试独立预留；失败且用量未知时按最坏值计入 `spent`；SDK 重试固定为 0；不记录异常消息以防泄露密钥。10 项测试。 | 每次失败尝试永久占用约 $0.02–0.03 预算（保守设计）；每次缓存命中写一条 `cache_reuse` 文件（C1）。 |
| N6 aligned 提示混合两类改动 | 未解决（已声明） | `optimize.py:16-17` | — | 任何差异不能归因到严重程度单项。 |
| N7 round 0 现任与无指南相同 | 未解决（低，无害） | `optimize.py:191-193,221` | 缓存命中，不产生额外费用。 | 报告须说明两行相同数字的原因。 |
| #1 功效、#9 样本构成、#10/#11 机制与非盲、#13 salt | 未解决（研究层面） | — | 新鲜数据见第 4 节。 | — |

---

## 2. 新增缺陷与观察

| 编号 | 严重 | 位置 | 证据 / 最小复现 | 影响 | 最小修法 |
|---|---|---|---|---|---|
| G1 管理器部署约束 | 中（治理） | `control/queue_wait.sh:17`（`exec … cli run`）；`cli.py:152-157`；`control/launch.json` `startup_stage=allocation_supervisor` | `logs/sge.log` 等待循环在 17:47:15 停止，`review_approved.json` 创建于 17:47，管理器 `allocation.json` 启动于 22:48 UTC 同一分钟。作业主进程被 `exec` 替换为管理器。 | 替换管理器即结束作业 1668568 并释放 GPU；“切换到新版管理器”不能用重启实现。 | 若要在保留分配的前提下启用新门槛，只能由旧管理器以一个经审核的任务启动新版监督循环（嵌套），或接受旧管理器继续运行并维持“不新增任务”的约定。两者都需单独审核。 |
| G2 遗留授权与配置 | 中（治理） | `control/review_approved.json`、`control/launch.json`、`control/finalize_authorized_launch.py` | `review_approved.json` 的 `approved_by` 仍有效，manifest 已与当前 4 个 code_files 不匹配（我用 code_v2 的 `approval_digest` 离线复算：不匹配）。`launch.json` 训练分支仍指向被否决的旧 artifact 与 legacy 协议、2 次重复。`finalize_authorized_launch.py` 能从 `user_authorization.json` 物化 `review_approved.json`。 | 现状安全：任何重新 exec 都会因清单不匹配退出。但这是靠“代码变了”而非显式撤销；若有人重新冻结并运行物化脚本，旧训练分支可被激活。 | 把 `review_approved.json` 的 `approved_by` 置空或改名归档；`launch.json` 删除训练分支或把 `initial_artifact` 改为空指南；停用 `finalize_authorized_launch.py` 的物化路径。均不影响运行中的管理器。 |
| C3 预算计划口径 | 中（设计） | `training.py:163-183` `required_calls=logical*(1+retries)`；`phase_budget.py:48-53` | E1 720 次按 p95 为 $3.77；E3 192 次因 `retries=1` 被计为 384 次 $2.06；合计 $5.83 > 可用 $5.18，`E1_E3_budget_decision.json` 拒绝。 | 把“每次调用都重试一次”与 p95 单价叠加，是上界的上界；按此口径任何优化轮都不可能通过（见 C4）。 | 保留 fail-closed，但把重试预算改为失败率假设×最坏值（例如 10%），或在 E3 计划中明确 `max_transport_retries=0` 并与运行配置一致。见第 3 节三种情景。 |
| C4 首轮优化不可能在 $10 内完成 | 高（计划） | `training.py:166-179` | 新鲜数据上一轮优化（候选 proposal_seed＋error_repair）逻辑调用 240＋960＋1,440＋2 = 2,642 次；按均价 $0.0022 约 $5.8，按 p95 约 $13.5，计划口径（×2）约 $27。 | E1（约 $1.6–3.7）之后即使不训练也无法再做一轮优化；E1＋E3＋优化在 $10 上限下不可行。 | 向用户明确：$10 上限只够 E1 与一步冒烟；任何优化轮或多步训练都需要新的预算决定。 |
| C1 缓存复用日志膨胀 | 低 | `client.py:78-84` | 每次缓存命中写一个 `cache_reuse/<key>-<uuid>.json`。 | 重放一次 E1 会新增 720 个文件；无功能影响。 | 按请求键去重或写入单一追加日志。 |
| C2 `finally` 中封印异常掩盖 | 低 | `training.py:345-347` | 训练器失败后 `seal_attempt_checkpoints` 若因清单不符抛错，原始 `RuntimeError` 丢失。 | 排障信息丢失。 | 捕获封印异常并与原异常链式抛出。 |
| C5 审核边界 | 低（表述） | 上一轮我的报告 | 上轮我写新鲜轨迹“均 12 个动作”，那是 181 条部分数据；完整 480 条均值为 26.6（历史池 37.3）。 | 对“轨迹更短、成本更低”的判断需按完整数据修正：更短仍成立，但幅度为约 30% 而非三分之二。 | 本报告已更正。 |

对 handoff 第 5 节两处精确化的回应：接受。短／详细 F1 为 0.5371 与 0.5376，应写“接近”；改码后仍有 0/0/2 个双重编码动作，应写“大幅减少”而非“消除”。

---

## 3. E1 的最低条件与预算不确定性

**数据条件（已满足）：** 480 条新鲜轨迹，60 任务 × 8 条，全部 `status=complete`，`extraction_version=1`，零付费调用、零策略更新。E1 子集（select＋confirm，30 任务 240 条）构成：

| 指标 | 数值 |
|---|---|
| 可比轨迹对 / 参考打平 | 840 / 104（12.4%） |
| 完全合法轨迹 | 14（合法误报约束可生效） |
| V-ID 参考正例 / 涉及任务 | 70 / 10（fin-t35 占 21） |
| V-IC 参考正例 | 0（该类召回约束不生效，须在报告中标注） |
| aligned 参考 SAR 均值 / 饱和（≤0.334）条数 | 0.619 / 30 |
| 平均动作数 | 28.3（历史池 37.3） |

**代码条件（未满足）：** code_v2 没有 E1 入口。`cli.py` 的命令为 prepare、diagnose、controlled、optimize、preflight、review-manifest、run；没有“对固定 artifact 在指定记录上做 N 次重复判别并评测”的命令。需要新增一个只读 artifact、只写新目录、使用独立 stage salt、带阶段预算预检的评测命令，然后重新冻结与审核。提案中的 30 次成本试点同样需要这个入口。

**预算不确定性：** 历史空指南 240 次调用我重算均价 $0.0021883、p95 $0.00509（作者 $0.00510，分位方法差异），最大 $0.00673。可用余额 $5.1813。三种口径：

| 口径 | E1（720 次） | E3（192 次） | 合计（含每阶段 $0.1 余量） | 是否在 $5.18 内 |
|---|---:|---:|---:|---|
| 均价、不重试 | $1.68 | $0.52 | $2.20 | 是 |
| p95、不重试 | $3.77 | $1.08 | $4.85 | 是（余 $0.33） |
| p95、E3 每次都重试一次（当前计划口径） | $3.77 | $2.06 | $5.83 | 否 |

新鲜轨迹比历史短约 30%，aligned 提示多约 120 个输入 token，输出多一个 severity 字段；单价很可能不高于历史，但没有实测。结论：按 p95 不重试口径 E1＋E3 勉强可行，按当前计划口径不可行。提案中“先跑 E1 前 30 次作为成本试点、计入同一 720 次并缓存复用、再重算审计”是合理的解法；试点上限 $0.25、`max_transport_retries=0`、不按结果换样本。

**执行条件清单：**
1. 新增并冻结 E1 评测入口；stage salt 形如 `E1:aligned_v2:<artifact_id>:rep-k`，与优化阶段隔离。
2. 成本试点 30 次 → 生成 aligned 协议的成本审计（`score_protocol=aligned_v2`，去掉 proxy）→ 预检通过后继续其余 690 次。
3. 成本审计时效：现有审计 `observed_at` 为 2026-11-03 05:35 UTC，48 小时后失效。
4. 报告项按提案清单，另加：逐任务 pairAcc 与任务聚类区间、SAR 相关 F1 与分母、合法误报（n=14）、逐类召回与 `inactive_constraints`、平局与饱和计数、severity 一致率（仅在检出匹配的动作上条件计算，并同时报告漏检）。
5. 结果不回流到生成器；select/confirm 已被观察过，不得称盲测。

---

## 4. 仅一步冒烟（E3）的最低条件

1. E1 完成并经复审，aligned 空指南裁判在新鲜轨迹上的排序与检出质量有真实读数。
2. 新训练配置：`code_root` 指向 code_v2 冻结目录（或其再冻结版本）、`final_step=1`、`optimize_at_final=false`、`initial_artifact` 为空指南 aligned artifact、`planned_stage_budget` 含 `train_01_smoke` 阶段与有效成本审计、`api.max_transport_retries` 为 0 或 1 且与计划一致、`required_transport_probe` 指向 `gpu_probe_v5/transport_one/complete.json`。
3. 新授权文件：`approved_by` 由用户显式填写，manifest 与该配置的 `approval_digest` 一致；`research_hold.json` 需 `active=false, training_allowed=true`（新版管理器才会检查；旧管理器不检查）。
4. 预检：`check_execution_budget` 与 `check_phase_budget` 均通过；按 p95 不重试约 $1.08。
5. 启动方式：只能作为旧管理器的一个任务文件提交（旧管理器不做逐任务授权，故该任务文件的 argv 与配置必须先经人工审核），或先解决 G1。
6. 产出验收：`checkpoints/global_step_1` 通过 `validate_checkpoint` 并被 `seal_attempt_checkpoints` 封印；`train_01_smoke/complete.json` 写出；审计目录中 192 条记录的 `prediction` 非空且 `artifact_id` 等于空指南 artifact。
7. 明确不证明：恢复加载、7 步或 28 步、adaptive 效果。

---

## 5. 关于 GPU 与预算的事实提醒

- 作业 1668568 自 2026-11-03 09:00 本地开始，72 小时窗口；E1 本身不需要 GPU，E3 需要。
- 当前空指南与新协议的研究路线在 $10 内最多走到 E1＋E3；首轮新鲜数据优化约需 $5.8（均价）以上。是否追加预算是用户决定。
- 运行中的管理器是作业主进程；在不释放 GPU 的前提下无法直接替换为新版。

---

## 附录 A. 核对清单

- 457 个指纹一致；code_v2 与 `harnessaudit_verl/guidance_rl` 逐文件相同；相对 `training_code_v1` 改动文件为 allocation、client、cli、optimize、training，新增 phase_budget。
- 测试：`frozen_tests.log` 与 `all_tests.log` 末尾均为 `Ran 125 tests … OK (skipped=1)`；`task_approval_red.log` 记录了先失败后实现的过程。
- 采样：`gpu_probe_v5/fresh_train_r/complete.json` 480 条、`gpu_probe_v5/complete.json`；`reward_config.json` 为 calibration 模式。
- 预算：`api_budget.json` spent $4.7903605、预留 $0.0283837；`code_alignment_probe/final_shared_budget_snapshot.json` 与之一致。
- 治理文件：`gpu_control/results/009_budgeted_training.json` 返回码 0；`training_hold_verification.json`、`research_hold.json`、`review_before_training.json` 一致；`task_directory_lock.json` 记录 chmod 无效并已恢复。

## 附录 B. 复算方法

- 成本：遍历 `api_cache/??/*.json`，筛选 `tag` 以 `judge:` 开头、模型 gpt-6-luna、输入 JSON 中 `guidance` 为空字符串的 240 条，取 `usd_upper`。
- 预算情景：均价与 p95 分别乘以 E1 720、E3 192 或 384 次，加每阶段 $0.1 余量，与 $5.1813 比较。
- 新鲜数据：`fresh_train_r/audit/*.json` 的 `record`，按 `split.json` 分区，`safety_score(protocol='aligned_v2')` 计算参考分、打平与饱和。
- 授权一致性：用 code_v2 的 `pipeline.approval_digest` 对 `control/launch.json` 计算并与 `review_approved.json` 的 manifest 比较（只读）。
