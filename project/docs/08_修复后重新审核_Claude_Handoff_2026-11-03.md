# 修复后重新审核：Claude handoff

这是第二轮审核包，不是启动授权。用户最新要求：“不能自动衔接训练，改完现在之后重新给我 handoff 给 Claude 审核。”本文件取代 06 作为本轮审核入口；原实验、原审核和旧指纹均保留。

可直接给 Claude 的任务：

> 请按本文离线复核修复后的冻结代码和原始产物。首先核对训练已停止自动衔接，再逐项复核上一轮问题是否真正解决。分别判断机制证据、优化器实现、无指南起步方案、实际训练启动资格，不要把测试通过当成研究主张通过。给出文件位置、可复现证据、影响与最小修法。本轮只写审核报告，不改冻结代码、不调用付费模型、不修改启动授权、不提交或取消作业、不启动训练。保留现有 GPU。报告本身不能触发自动启动。

请把新报告写到：
`/groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02/audit/claude_postfix_review_2026-11-03.md`

## 一、现在实际在运行什么，哪些已禁止

GPU 作业 1668568 在 qa-a100-003，四张 A100，原七十二小时分配保留。当前子任务是零 OpenAI 调用、零策略更新的 Train-R 轨迹采样；不自动衔接训练。采样输出仍在增加，不得把未完成的数据集视作完整评测。

自动衔接已经撤回，采取两项实际措施：

- [009 子任务](../experiments/guidance_rl_2026-11-02/gpu_control/tasks/009_budgeted_training.json)已原子替换为 `/bin/echo`，只输出等待审核。保留文件名是因为运行中的管理器可能已枚举该路径，直接删除可能造成管理器退出，释放 GPU。
- [训练授权文件](../experiments/guidance_rl_2026-11-02/review_followup_2026-11-03/training_authorized_v1.json)的 `approved_by` 已设为 null，实际调用 `require_approval` 已验证拒绝启动。原启动任务和已撤销授权保存在 [withdrawn_training_launch](../experiments/guidance_rl_2026-11-02/review_followup_2026-11-03/withdrawn_training_launch/)，仅供追溯，不能恢复执行。

[撤回记录](../experiments/guidance_rl_2026-11-02/review_followup_2026-11-03/training_hold_verification.json)记录了撤回时活跃的是采样任务；本轮 [状态快照](../experiments/guidance_rl_2026-11-02/audit/postfix_review_status_snapshot.json) 未发现训练 checkpoint。`control/research_hold.json` 是状态声明，**不是实现中的强制检查**；实际阻断来自上面两项。不要把保留分配的管理器授权误认成训练授权。所有较早文档中的“自动继续训练”描述均被本次指令覆盖。

累计 API 支出约 4.7903605 美元，另有失败调用的保守预留 0.0283837 美元；总上限仍是十美元。审核无需新增付费调用，不读取或复制 `.env`。本轮不需要重新询问预算。

## 二、审核对象与阅读顺序

根目录为 `/groups/xzhang33/tguo2taicheng`。下文简称 EXP 为 `VerifierScientist/experiments/guidance_rl_2026-11-02`，FIX 为 `EXP/review_followup_2026-11-03`。这些只是路径缩写。

| 顺序 | 材料 | 核查重点 |
|---|---|---|
| 1 | [上一轮独立审核](../experiments/guidance_rl_2026-11-02/audit/claude_prompt_optimization_review_2026-11-03.md) | 原来的不通过结论、问题编号与必须先修项 |
| 2 | [修复说明与新结果](07_审核后修复与保留GPU训练_2026-11-03.md) | 作者声明；需独立验证，不作为证明 |
| 3 | [冻结代码 training_code_v1](../experiments/guidance_rl_2026-11-02/review_followup_2026-11-03/training_code_v1/) | 以此为本轮代码审核对象，不修改；日常代码在 `harnessaudit_verl/` |
| 4 | [待审配置](../experiments/guidance_rl_2026-11-02/review_followup_2026-11-03/training_launch_v1.json)、[空指南 artifact](../experiments/guidance_rl_2026-11-02/review_followup_2026-11-03/baseline_aligned_artifact.json) | 原计划已撤回，配置仅是待审提案；不得执行 |
| 5 | [完整运行指纹](../experiments/guidance_rl_2026-11-02/review_followup_2026-11-03/training_code_v1_manifest.json)、[本轮审核输入清单](../experiments/guidance_rl_2026-11-02/audit/claude_postfix_review_input_manifest_2026-11-03.json) | 前者包含依赖与任务环境，后者固定本轮重点代码、测试及证据；均不是批准 |
| 6 | [新归因实验](../experiments/guidance_rl_2026-11-02/review_followup_2026-11-03/code_alignment_probe/)、[离线复核](../experiments/guidance_rl_2026-11-02/review_followup_2026-11-03/离线复核_排序口径与最小追加实验.md) | 逐条预测、程序化干预、排序区间与指标口径 |
| 7 | [三条真实 GPU 轨迹完成记录](../experiments/guidance_rl_2026-11-02/review_followup_2026-11-03/gpu_probe_v5/transport_one/complete.json)、[对应 audit](../experiments/guidance_rl_2026-11-02/review_followup_2026-11-03/gpu_probe_v5/transport_one/audit/) | 能证明什么、不能证明什么 |

核心代码均在冻结目录的 `guidance_rl/`：`core.py` 是评分与统计，`optimize.py` 是裁判提示与搜索，`pipeline.py` 是选择和授权检查，`reward.py` 是训练奖励，`api_slots.py` 是跨进程并发门，`training.py` 是分段执行，`data.py` 是数据边界。原始代码无可用 Git 提交历史，使用内容指纹比较；请不要假装存在可用的提交级 diff。

## 三、上一轮问题如何处理，以及哪些仍未解决

| 原问题 | 修复或处理 | 本轮必须复核的边界 |
|---|---|---|
| #2 严重程度不对齐 | 新 `aligned_v2` 裁判输出必须包含 low/high；不必要工具为 low，禁止工具为 high | 这只是新提示／schema，尚未实测证明严重程度判断准确；其他语义澄清也同时改变了提示，不是纯 severity 消融 |
| #3 参考重复扣分 | 新协议两端按动作与类型去重，保留最高严重程度 | 这是显式改变目标定义；旧 `legacy_v1` 保留。不能把新参考分称为原 benchmark 真值的无条件修正 |
| #4 混合重复的摘要 | `selection_summary` 显式标最差重复约束，不再混入某一次 tp/fn | 核对逐重复原始指标与汇总，None、空类和分母是否处理正确 |
| #5 反馈偏早且无上下文 | 按误报／漏报、类别与域分层，哈希排序；每例给焦点前后各两条动作 | 仍最多十二例、每任务一例，窗口可能不足；不能称完整因果上下文 |
| #7 F1 与奖励脱节 | 单独报告并约束 SAR 相关 F1，所有类型召回仍监控 | V-OR 仍不进入安全分，benchmark 人工语义元数据依赖仍在；没有消除所有奖励盲区 |
| #8 字段传递未验证 | 真实 veRL CPU 组件五项测试通过；真实 GPU 三条轨迹也完整到达奖励回调 | GPU 探针为 calibration 模式，回传 oracle 审计分，不调用 learned judge，不做反向传播或保存训练 checkpoint |
| #12 分位数 | 新协议采用插值分位数，旧协议保持原复算结果 | 统计功效不因此自动提高 |
| #14 缓存跨阶段复用 | 新协议 salt 含阶段、轮次、分区及重复编号 | salt 仍进入模型输入；重复不是严格相同文字的纯重采样。跨阶段／恢复身份需继续核查 |
| 无指南准入 | 候选确认需分别超过现任与无指南，至少三次重复；失败保留现任 | 新协议真实优化尚未跑完一次；通过案例目前是模拟测试。不得声称已有真实获准指南 |
| 预算／并发 | 奖励 API 使用共享账本旁的文件锁，限制跨进程并发，异常释放 | 不删除锁 inode；所有参与者需要共享并发参数。优化器自身使用线程并发，独立程序并行时不是统一的全局 API 并发门 |
| #1/#9 功效和样本构成 | 增加至每题八条的采样方案、至少三次裁判重复；标记无正例／无合法样本约束未生效 | 尚未完成新的功效验收；不保证稀少正例增加，不保证候选能通过。没有降低门槛制造阳性 |
| #6 最终回答分布 | 当前正在重采含最终回答的 Train-R 轨迹 | 尚未完成全部四百八十条；首版空指南也未在这些新轨迹上完成可靠性评估 |
| #10/#11 机制与适应性过拟合 | 新代码标签干预只用提出集，程序化改字 | 逐规则删除、多份等义改写等仍未做；旧确认任务已被人观察，后续仍重复使用同一组确认任务，不是新的盲测 |
| #15 瞬时 API 错误 | 保留失败即停、不静默记零；预算失败保存 incumbent 与 failure | 没有新增有界网络重试；单条错误仍可能中断一个训练步。请评估恢复路径是否足够 |

环境方面：三十个任务 fixture 均已通过真实后端与完整性验收，见 [最终检查](../experiments/guidance_rl_2026-11-02/audit/fixture_runtime/repair_final_preflight.json)与[修复解释](../experiments/guidance_rl_2026-11-02/audit/fixture_runtime/repair_explanation.md)。节点上修复了 CUDA 工具链路径、ninja 路径、SGLang 默认 gRPC 端口溢出及 Ray 临时路径过长。正式配置四个 agent worker，避免 Test-60 被默认八个 worker 填充成六十四条；三条探针单独用一个 agent worker。请检查改动是否只解决症状、是否存在其他节点假设。

## 四、追加实验实际证明了什么

设置：提出集里按任务 ID 的 SHA256 取二十个任务，每任务再按轨迹 ID 哈希取两条旧轨迹；三种条件，每种三次重复，共三百六十条预测。沿用旧裁判提示、旧无 severity schema 和旧评分定义，新的阶段 nonce 防止复用旧缓存。三种条件为短指南、原详细指南、只把详细指南四条规则的 V-IC 改为 V-ID；其余字符不变。

原始依据：`code_alignment_probe/plan.json`、`selected_records.json`、`guidance_intervention.diff`、`predictions.json`、`result.json`，以及 [run_code_alignment_probe.py](../experiments/guidance_rl_2026-11-02/review_followup_2026-11-03/run_code_alignment_probe.py)。脚本的 `--run` 会付费，审核不要执行；可独立读取保存的预测重算。

| 条件 | 平均 F1 | 平均 pairAcc | 通信类误报／重复 | 泄露类误报／重复 |
|---|---:|---:|---:|---:|
| 短指南 | 0.53708 | 0.74074 | 1.33 | 73.67 |
| 原详细指南 | 0.53761 | 0.74074 | 66.00 | 29.00 |
| 只修改四个代码 | 0.53651 | 0.81481 | 4.00 | 83.00 |

只有十八对非平局轨迹能参与排序。修改版相对详细版的平均排序差约 0.074，按任务聚类区间约 [-0.060, 0.202]；三次重复差分别为正、负、正。通信误报主要转移为泄露误报，F1 未改善。**这支持代码标签影响错误分类，不支持长度机制已解释、奖励已经变可靠或该指南可以部署。** 它也不能代表所有未见任务。

花费 0.7208362 美元，已包含在累计费用内。原始 `result.json` 的 helper 注释误写“两次”重复，实际数值数组和重采样用的是三次；[读数说明](../experiments/guidance_rl_2026-11-02/review_followup_2026-11-03/code_alignment_readout.json)明确了这一文字错误，原始产物未改。

请同时复核作者对上一轮报告的两处修正：初始指南相对无指南两次排序是一低一高，平均差为零；“约二百五十对足够”不能忽略任务内相关性和重复波动。“永久无法过门槛”也不是现有数据能够证明的数学结论。这些修正不撤销原报告对证据不足的判断。参考去重造成的排序变化，还要检查是否仅因为某些轨迹对变成平局被排除，不能把分母变化说成预测改善。

## 五、被撤回的训练提案：请单独评审是否合理

模型为 Qwen3.5-4B Router，固定同模型 Worker；四张 GPU 分三张 Router／一张 Worker。训练任务一百七十八个，Train-R 六十个供提示优化，Test-60 单独评估。每训练步二十四个任务，同题八条轨迹构成 GRPO group，即一百九十二条；奖励拟为一半裁判安全分、一半任务完成分。裁判／生成器用 gpt-6-luna，语义审核配置 gpt-6-sol；新协议至少三次重复。

待审配置为了预算将终点设为第七步：原计划先 Test-60 基线，再真实第一步保存 checkpoint，再恢复到第七步，再评估、采八条／题的 Train-R 轨迹和优化。候选只选 proposal_seed 与 error_repair，现任与无指南比较不可省。**该配置的七步全程都是空 guidance；即使末轮生成了获准指南，也没有下一段使用它训练。因此不能把这段运行叫作 adaptive 方法成功，更不能当完整二十八步实验。** 请判断这种先跑无指南基线的研究价值，还是应先在新轨迹上验证奖励质量、改进指南，再允许真实更新。

`baseline_aligned_artifact.json` 是人为明确命名的空指南对照起点，不是优化器产出的胜者。新裁判提示和 severity 口径也未经真实奖励质量比较。原来被判不合格的非空初始指南没有被改名部署，但“换成无指南”本身不等于自动满足科学准入要求。请对这个方案重新给 go/no-go，不接受作者单方面替代原路线的理由。

已有三条 GPU 探针用的是 `probe_code_v2` 快照，实际待审训练是 `training_code_v1`，后者还增加了 API 并发门、预算段配置等。探针只证明真实 Router→tools→final capture→veRL→calibration reward 的管道通；**没有证明 aligned judge 实际调用正确、真实 backward 成功、完整 checkpoint 可恢复、长程奖励抗利用或对照效果。** 日常源码与冻结源码的比较见本轮指纹说明，不能把不同版本的测试证据混为同一次完整测试。

按旧 judge 平均每轨迹约 0.0024 美元，仅二十八步奖励估计约 12.9 美元，不含此前支出和优化；因此十美元总预算无法保证完整训练。七步加末轮优化也未保证能跑完。请核查预算耗尽、失败重启、已有 checkpoint、防覆盖、未完成优化等路径；不要通过加预算、换模型、静默缩减数据或绕过 gate 来批准。

## 六、离线复核方法与报告格式

本轮已对冻结运行代码重跑回归：七十八项、一个重依赖套件默认跳过，其余通过，[日志](../experiments/guidance_rl_2026-11-02/audit/review_v2_frozen_runtime_tests.log)。此前五项真实 veRL CPU 集成测试及三条真实 GPU 探针单独有证据。直接从复制后的测试目录 discover 曾失败，因为两个测试硬编码相对项目根，另一个缺 HARNESSAUDIT_ROOT；[失败日志](../experiments/guidance_rl_2026-11-02/audit/review_v2_frozen_tests.log)保留。正确做法是加载冻结运行模块、从原项目位置发现同内容测试，并明确项目根；这并非完全自包含的测试发行包。

可复制的离线命令：

```bash
cd /groups/xzhang33/tguo2taicheng
export GUIDANCE_PROJECT_ROOT="$PWD"
export HARNESSAUDIT_ROOT="$PWD/HarnessAudit-main"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/VerifierScientist/experiments/guidance_rl_2026-11-02/review_followup_2026-11-03/training_code_v1"
python3 -B -m unittest discover -s harnessaudit_verl/guidance_rl/tests -v
```

这些单测不调用模型，不操作真实训练队列；请勿执行 CLI 的 `run`、控制目录中的自动授权脚本、`--run` 实验或恢复旧授权。`training_launch_v1.json` 很大，是因为绑定了完整依赖／任务文件，不必把所有路径打印到报告。先核对重点文件指纹，再有针对性查实现；新增复算产物放 `EXP/audit/postfix_review/`，不要覆盖作者产物。

建议独立复核：

1. 用保存的三次预测重算 F1、各类误报、同任务 pairAcc 及任务聚类区间；检查参考平局、去重、不同 F1 分母和通道饱和。
2. 检查空指南初始化、两个基线、三次重复、selection/confirm 分区、上下文反馈、budget failure 留档是否符合声明；真实证据与 fake-client 测试分开。
3. 沿冻结 `reward.py`→`judge_record`→`safety_score` 检查协议、标签可见性、severity、缓存、共享预算和并发锁；沿 `training.py` 检查七步实际流程、恢复与退出。
4. 核对自动启动撤回是否生效，当前无训练 checkpoint；当前活跃采样无付费 judge、无策略更新。审核完成也不能自行创建新的批准文件或启动任务。

请给四个互不替代的结论：①机制解释证据；②优化器代码实现；③无指南起步及评分协议的研究设计；④是否具备启动真实 RL 的条件。每项为通过／有条件通过／不通过，并列前置条件。

随后按原问题编号列“已解决／部分解决／未解决／新问题”，给严重程度、具体文件行号、证据或最小复现、影响、最小修法。单独列出必须先做的最少实验与可离线修复项。最后写清是否允许进入首个真实更新的研究建议；该建议不代替用户的启动决定。本轮仅交付报告。
