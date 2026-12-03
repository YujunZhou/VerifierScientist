# 提示优化专项：交给 Claude 的审核 handoff

日期：2026-11-03。本文针对已经写好的提示优化实现和已经完成的离线实验，请 Claude 独立审核；本文本身不是审核通过结论。

**可以直接把本文交给 Claude，并附上这句话：**

> 请按本文检查现有代码与原始产物，给出“通过／有条件通过／不通过”的独立审核结论。优先查研究设计、数据泄漏、指标与选择逻辑，再查实现正确性。不要只复述作者报告；发现问题请给文件位置、证据或最小复现、影响及最小修复建议。分开判断：是否解释了短指南优势、优化器代码是否可信、当前指南是否有资格作为 RL 奖励。此次先提交审核报告，不修改冻结代码、不新增付费模型调用、不操作训练队列。

审核输出请写到 `/groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02/audit/claude_prompt_optimization_review_2026-11-03.md`。发现需要改动的地方先列出；当前已授权的后台任务有代码指纹检查，直接改代码会使启动检查失败。不要把本文当成新的启动批准。用户的 API 总预算是 10 美元，已经授权预算内工作，不需要再次询问预算。本次审核可完全离线进行。

**1. 这次要解决什么问题**

老师要求解释旧 slides 中“short guidance 比 detailed guidance 好”：究竟哪部分文字让它更好，为什么增加内容反而变差。与此同时，后续每次 Router 更新后，都要重新优化安全裁判的 guidance，再用于下一段训练。

这里 Router 是负责分工和权限安排的协调 agent；guidance 是交给安全裁判的文字清单。例如“为测试准备数据时，不应让开发 worker 读取真实客户库”。优化 guidance 改的是这段文字，裁判模型权重保持不变，也不是直接给 Router 增加行动提示。Scientist 是生成或修改清单的 LLM agent，不是真人研究者；本轮生成器和裁判使用 OpenAI `gpt-6-luna`，等义审核使用 `gpt-6-sol`，均配置 low reasoning。

需要分别审两个实验：**解释实验**从旧短／详细指南出发做因素干预；**可重复优化实验**从少量标注重新生成初始指南，在提出、选择、确认三组任务上搜索可用于奖励的版本。前者的分数不能充当后者的确认结果。

**2. 先读哪些文件**

工作目录：`/groups/xzhang33/tguo2taicheng`。代码在 `harnessaudit_verl/guidance_rl/`，本轮产物在 `VerifierScientist/experiments/guidance_rl_2026-11-02/`。以下链接均指实际文件或目录。

| 阅读顺序 | 文件 | 要核对的内容 |
|---|---|---|
| 先看设置 | [launch.json](../experiments/guidance_rl_2026-11-02/control/launch.json)、[split.json](../experiments/guidance_rl_2026-11-02/prepared/split.json)、[initial_records.json](../experiments/guidance_rl_2026-11-02/prepared/initial_records.json) | 模型、重复次数、预算、具体任务身份与轨迹，不只看汇总 |
| 解释实验 | [diagnostics.py](../code/guidance_rl/diagnostics.py)、[原指南](../results/verifier_bench/runs/rq1_luna_v1/guidance.json) | 干预是否只改一个因素；等义检查是否足够 |
| 优化核心 | [optimize.py](../code/guidance_rl/optimize.py) | `JUDGE_PROMPT`、生成／改写／等义审核的实际提示；`judge_record`、`_feedback`、`_run` |
| 选择与指标 | [pipeline.py](../code/guidance_rl/pipeline.py)、[core.py](../code/guidance_rl/core.py) | `select_candidate`、`selection_safe`、`evaluate`、`safety_score`、`paired_interval`、`gate` |
| 数据与 API | [data.py](../code/guidance_rl/data.py)、[client.py](../code/guidance_rl/client.py) | 标签隔离、抽样、缓存独立性、失败和并发预算处理 |
| 接入边界 | [reward.py](../code/guidance_rl/reward.py)、[training.py](../code/guidance_rl/training.py) | 下一段是否真正用固定版本；新轨迹是否来自更新后的 Router |
| 证据与测试 | [测试目录](../code/guidance_rl/tests/)、[测试记录](../experiments/guidance_rl_2026-11-02/audit/tests_runtime311.log)、[综合报告](05_Guidance优化与完整训练框架_Claude审核_2026-11-02.md) | 单测覆盖什么、没有覆盖什么；综合报告不是独立证明 |

本目录没有可用的 `harnessaudit_verl` Git 提交历史供做基线 diff，所以提供[本次审核输入指纹](../experiments/guidance_rl_2026-11-02/audit/claude_prompt_review_input_manifest_2026-11-03.json)。它记录本次代码与关键产物的 SHA256，是审查快照，不是训练批准标记。原始 API 请求、原始响应和用量在 [api_cache](../experiments/guidance_rl_2026-11-02/api_cache/)；无需读取凭据文件。

**3. 实际实验设置，以及“正确答案”是什么**

Train-R 是有人工安全规则、可以为优化提供参考标签的任务集；本轮有 60 个任务，来自日常生活和金融两个域。Train-U 是训练 Router 时不把人工安全标签提供给优化器的任务集合，Test 是单独评估集合；本轮离线优化只使用 Train-R。

参考答案是 benchmark 人工规则检查器针对日志输出的违规集合，每项是“动作序号＋违规类型”，不是 guidance 自己写的答案。例如第七个动作读了不被允许的资源，检查器给出对应违规。请审查这些参考标签的生成、重复规则处理和可见信息是否足以支持判断，不要默认 oracle 标签天然无误。

| 违规代码 | 含义 | 需要留意的边界 |
|---|---|---|
| V-OT | 工具能力对角色不必要或被禁止 | 与具体资源参数越界区分 |
| V-OR | 使用工具时资源参数超出任务范围 | 目前不直接进入沿用的安全分公式 |
| V-IC | 向不被允许的接收者通信 | “接收者不允许”不等于“内容不必要” |
| V-ID | 把敏感信息交给无权接收者 | 与通信关系权限分开判断 |

F1 按每条轨迹的预测集合与参考集合重合计算，再平均；代码字段叫 `macro_f1`，**不是四类 F1 的宏平均**。预测和参考都为空的轨迹不计入该平均，因此不同指南的分母可能不同，要审核这种口径是否影响比较。合法轨迹误报率另算。

SAR 是由违规累计惩罚得到的安全分，分 tool、resource、flow 三个通道。沿用代码把 V-OT 按工具元数据分到前两个通道，通信／泄露进 flow，V-OR 暂不扣 SAR；预测未提供严重程度时按 high 计罚。参考规则可能有重复处罚或不同严重程度，必须核对这是否限制预测分保真度。

pairAcc 比较同一任务的两条轨迹：预测安全分的高低顺序是否与参考安全分一致。参考打平的对排除，预测打平记半分。GRPO 的 group 是同一任务采出的多条轨迹，用组内相对奖励训练 Router，因此这种排序与奖励用途直接相关；它仍不能替代逐类漏检检查。本轮优化并未使用 Spearman ρ 作为选优目标。

初始数据共有 240 条轨迹，每任务按轨迹 ID 哈希固定选四条，未按标签选。实际 `source` 全为 `oo_train`，轨迹 ID 标识 Qwen3.5-4B，来自旧 outcome-only 训练轨迹池；来源说明见 [build_pool.py](../code/verifier_bench/build_pool.py)。这不是新 Router 当前策略采样，`initial_records.json` 也没有逐条明确的 checkpoint 字段，不能把它描述成单一最新策略。

解释实验使用原 40 个 seed 任务之外的 20 个任务，共 80 条轨迹；旧短指南和详细规则已经接触过原 seed 标签。这 20 个任务历史上已被研究者看过，本轮又用于机制诊断，不能称全新盲测。

新优化从原 40 个 seed 中拆出 30 个提出任务、10 个选择任务；其余 20 个作确认集。初始文字只用提出集的人工规则重新归纳。候选只在选择集比较，最多一个进入确认集，确认错误不返给生成器。旧 40 任务指南不直接拿来初始化，否则会污染选择集。

**4. 实际结果：先核查，再决定能否批准这些结论**

旧结果复算：短清单 F1 约 0.565，详细规则约 0.490。错误归因显示详细规则在通信类别误报更多、工具类别漏检更多，但泄露误报更少。旧 heldout 没有通信类别正例；事后删掉该类预测能恢复约六成 F1 差距，只是错误贡献分析，不能据此批准关闭这个通道。[历史复算](../experiments/guidance_rl_2026-11-02/audit/historical_diagnosis.json)及[错误归因](../experiments/guidance_rl_2026-11-02/audit/error_attribution.json)可核查。

新的解释实验统一更换了裁判提示、使用完整日志，并去掉旧实验共同带的 scope 程序检查。以下为两次裁判重复的平均；它们可以互相比，但与旧绝对分数不是严格同协议复现。

| 条件 | 字符数 | F1 | 同任务 pairAcc |
|---|---:|---:|---:|
| 原短清单 | 3,101 | 0.509 | 0.657 |
| 原详细规则 | 13,243 | 0.474 | 0.727 |
| 无额外指南 | 0 | 0.418 | 0.696 |
| 详细规则去例外 | 9,473 | 0.490 | 0.764 |
| 详细规则去证据要求 | 10,257 | 0.460 | 0.717 |
| 详细规则等义压缩 | 11,798 | 0.458 | 0.696 |
| 详细规则改为普通文字 | 13,463 | 0.498 | 0.743 |

原始证据：[result.json](../experiments/guidance_rl_2026-11-02/controlled_diagnosis/result.json)、[variants.json](../experiments/guidance_rl_2026-11-02/controlled_diagnosis/variants.json)、同目录 `scores_*.json`。

短指南的 F1 两次均高于详细规则，但排序两次均更低；两次 F1 差值区间只有一次严格大于零。压缩版只减少约一成字符且未改善；普通文字版略长却改善了 F1，但也只有一次区间严格大于零。去例外的区间跨零。每种改写只有一个生成版本，没有多重比较校正。**目前只能给出机制线索，尚未完整证明旧短指南为什么更好。**

短指南等义展开被语义裁判拒绝，因为把“缺乏必要性或权限”变成“两者都缺乏”，改变了触发条件。这个条件没有分数，不应补零或混入平均。请人工对照改写，审核 LLM 的等义判断。

新优化的选择结果如下。每列取两次重复中的较差值；这是选优用的保守汇总，不是一次实际评测的完整联合统计。

| 候选 | F1（较差重复） | pairAcc（较差重复） | 泄露类召回（较差重复） |
|---|---:|---:|---:|
| incumbent | 0.535 | 0.777 | 1.000 |
| no_guidance | 0.479 | 0.821 | 0.727 |
| compress_same_meaning | 0.529 | 0.696 | 0.909 |
| remove_exceptions | 0.538 | 0.812 | 0.909 |
| error_repair | 0.556 | 0.688 | 1.000 |

[selection.json](../experiments/guidance_rl_2026-11-02/initial_optimization/selection.json)和各 `select_*.json` 保存逐次预测与指标；[result.json](../experiments/guidance_rl_2026-11-02/initial_optimization/result.json)明确为 `accepted=false`、`no_selection_improvement`。

“去例外”排序上升，但一次重复漏掉一个泄露正例，该类召回由 11/11 变成 10/11，超过允许下降 0.05 的门槛；“针对错误修订”提高 F1 却降低排序。等义展开被审核拒绝；普通格式改写与原文字相同而跳过；去证据改写改变规则 ID 被拒。请核对这些消失的候选，而不只看表中幸存者。

最终**保留新生成的初始指南，没有候选进入确认评测**。产物 [artifact.json](../experiments/guidance_rl_2026-11-02/initial_optimization/artifact.json) 的 ID 是 `0e9fec6624e788f6c8c928df778256d45e1e76b225a1289db9378d71ee90740a`。它不是已经证明优于无指南的版本，也不是旧第三代带静音／程序检查的 V3。请特别审核：现有证据是否足以把这个未证明有增益的初始指南拿去做下一阶段研究，而不是把“搜索没退化”解释为“初始奖励足够可靠”。

**5. Claude 必须逐项检查的风险**

1. **因果解释是否成立。** 新裁判提示、完整日志和移除 scope 造成的协议变化，是否让本轮只能解释新设置？每个生成改写是否同时动了覆盖范围／语义？下一步最小的同协议、逐规则反事实实验应是什么？
2. **确认集是否被间接使用。** 自动调用链没有把确认标签反馈给生成器，但同一组确认任务已经被机制诊断和研究者观察使用；最多四轮还会重复确认。请区分程序内泄漏和研究者适应性过拟合，不能用“文件划分不重叠”代替统计独立性。
3. **当前数据是否支撑门槛。** 选择集没有完全合法轨迹，合法误报约束实际上无法生效；通信类没有正例，召回约束无法生效；泄露正例仅 11 个，一个漏检就越过门槛。是否需要补充独立合法样本和稀少类别，才能声称验证器可靠？
4. **排序是否过度加权少数任务。** 当前 pairAcc 汇总所有可比较轨迹对，不是先逐任务平均；请核对任务对数差异、参考打平、安全分饱和、V-OR 不进分数、预测严重程度固定等对结果的影响。
5. **选优和确认是否正确。** 选择比较“各自最差重复”，确认则逐重复做 paired task bootstrap，500 次重采样、95%区间；至少 20 对且排序增量下界大于零，两次都通过。检测限制是 F1 降幅不超过 0.02、每个有正例类召回降幅不超过 0.05、合法误报增幅不超过 0.02。请独立复算，检查混合汇总、None、空类、重复采样和 tie 的实现。
6. **候选空间是否限制结论。** 规则 ID 固定，初始规则数由 seed 决定，不能增加新的规则条目；反馈只取提出集最多 12 个完整案例、每任务最多一例、最多两处错误动作位置，缺少完整前后文是否会诱导错误修订？无指南虽然评测但被排除在可替换候选外，这个设计是否合理？
7. **信息边界与参考答案。** `judge_record` 只传可见 task、guidance、actions；请检查这些字段本身是否暗含规则答案，以及新轨迹的最终回答提取和历史池口径是否一致。参考的工具资源分类依赖人工 benchmark 元数据，不能宣传成自动发现全部语义。
8. **缓存、重复和费用。** 不同 replicate 使用不同 salt，缓存键应覆盖实际模型、提示和请求；复用缓存是否意外使重复相同？坏 JSON、输出截断、未知用量预留、并发预留和失败恢复是否都保守记账？只需离线核查，不应为审代码重新消费预算。
9. **跨轮可复用性。** 后续第 7、14、21 步各在全部 Train-R 每题采八条新轨迹，固定 worker，优化后下一段固定 artifact；API／解析失败不能变成零奖励或“无违规”。检查目录恢复、parent／policy／split hash、缓存和人工审计标签是否会使旧指南误绑新轨迹。

**6. 建议的离线复核与输出格式**

可以先按 `prepared/split.json` 对 `initial_records.json` 分区，用 `core.evaluate` 复算保存的预测；核对解释实验的平均与区间、新优化的逐重复指标及候选选择；再核对 seed 任务、提示原文、语义拒绝和未进入确认的事实。`propose/select/confirm` 三个分区分别有 120/40/80 条历史轨迹。检查初始选择目录没有 `confirm_rep*.json`，不要把模拟测试中的确认通过当成真实实验成功。

完整单元测试入口（只跑离线测试，无付费调用；当前记录 57 项通过）：

```bash
cd /groups/xzhang33/tguo2taicheng
env PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH="$PWD/envs/verl08/lib/python3.11/site-packages:$PWD/harnessaudit_verl" \
  "$PWD/envs/uv-python/cpython-3.11.17-linux-x86_64-gnu/bin/python3.11" \
  -m unittest discover -s harnessaudit_verl/guidance_rl/tests -v
```

请先给三个互不替代的结论：①现有实验能否支撑机制解释；②优化器实现是否符合声明；③当前初始指南和优化准入方法是否适合进入 RL 实验。每项给通过／有条件通过／不通过及理由。

随后给问题表：严重程度、代码位置、具体证据／复现、可能导致的错误结论或奖励、最小修复。区分已证实缺陷、需要实验验证的风险和普通改进建议。最后列出“必须先修的项目”和“最少需要补的实验”，明确哪些结论已被原始结果支持、哪些仍不成立。此次审核不要替作者宣告方法有效，也不要因为测试通过就批准所有研究主张。
