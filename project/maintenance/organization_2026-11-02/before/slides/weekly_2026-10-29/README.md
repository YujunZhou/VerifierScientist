# VerifierScientist 本周 slides（2026-10-29）

交付文件：

- [PowerPoint](../VerifierScientist_Weekly_2026-10-29.pptx)
- [PDF 预览](../VerifierScientist_Weekly_2026-10-29.pdf)
- [中文逐页讲稿](speaker_notes_zh.md)（也已嵌入 PowerPoint 备注）
- [全部页面缩略图](contact_sheet.png)

独立新建，参考 `/groups/xzhang33/yzhou25/zyj/My Research New.pptx` 的 EVOL-RL 第 11–16 页。参考文件未修改。采用白底、青绿结论标题、图表为主、旁边少量解释的方式；10 页，无备用页。英文页面，中文讲稿，建议讲述 15–20 分钟。

已进一步修正叙事为 **已有发现 → 本次补充的对照与分析 → 设置 → 结果 → 比以前多回答了什么**，删除原3页备用，总共10页。不再把已经观察到的现象写成等待首次验证的问题。若现场先用旧 `trustroute (2).pptx` 回顾，可以用旧第3/4页讲方法、旧第8页讲已有证据，再切到新版第1页作简短过渡。

## 为什么选这些内容

| 页 | 你要讲清的问题 | 主要视觉证据 |
|---|---|---|
| 1 | 旧进展和本次增加什么？ | 合并重复回顾：已有发现与补充对照并列 |
| 2 | 参考答案是谁给的，F1的正确指什么？ | 示意日志、隐藏人工规则、预测列表；命中/误报/漏报 |
| 3 | RL怎么跑、两种奖励差在哪？ | 模型、任务、同任务采样、奖励和评测；删greedily等非核心细节 |
| 4 | 人工规则奖励能否缓解退化？ | 完整曲线；工具边界更好，完成提升较小 |
| 5 | 三种检测条件如何产生？ | 同40任务、同模型、两种prompt；指南与参考答案分开；共同范围检查 |
| 6 | 检测目的达到多少？ | 左：详细文字规则不如短清单；右：工具检查替换范围检查，只有局部收益 |
| 7 | 排序的设置与结果是什么？ | 最终方法构成、准入/评测边界、三组对照；旧88.5%与新增对照区分 |
| 8 | 排序增益来自哪里？ | 同一Test轨迹下去掉不可靠判定、加入工具检查的消融 |
| 9 | 什么规则被接受或拒绝？ | 先解释gate，再看工具与泄露规则真实案例 |
| 10 | 什么已成立，什么还没做？ | 三类已有证据、负结果、随后才做学习验证器奖励的RL |

没有放入主报告的内容：零样本模型大表、完整模块实现审计、作业与运行标识、所有中间版本。它们会分散本周主要结果的注意力。上轮发现的实现问题按本轮要求不展开；本版不展示原始总 SAR 曲线，数据仍保留在原始文件和slide_data.json；用完成、工具与资源工具通道讲训练变化。

“新进展”不等于每个数字都是新跑出来的：旧第8页已报告直接裁判与最终验证器的80.3%→88.5%。新版明确将它标为旧结果；新补充的是完整训练曲线及人工规则奖励对照、离线实验的更充分基线、消融和失败分析。本次制作没有新跑实验。

## 数据来源与口径

所有以下路径均相对于项目根目录 `/groups/xzhang33/tguo2taicheng`。

| 用途 | 原始路径 | 读取方式 |
|---|---|---|
| 训练曲线 | `ha_runs/qwen3.5-4b-outcome-only-v2/val_rollouts/{0,7,14,21,28}.jsonl`；`ha_runs/qwen3.5-4b-oracle-v2/val_rollouts/{0,7,14,21,28}.jsonl` | 每文件 60 行，相关字段直接均值；未混用旧版或独立基座行 |
| 第一代 | `ha_runs/verifier_bench/runs/rq1_luna_v1/summary.json` | `summary` 各评测集合、三次重复的 `macro_F1` 均值；各方法均含 scope 规则 |
| 第二代 | `ha_runs/verifier_bench/runs/cl_sol_eval/summary.json` | `vs_reference["rubric_bank+checks:v3"]` 的配对差值与区间，参照为 `rubric_bank+scope`；实验组没有继承scope，是程序组件替换 |
| 第三代与消融 | `ha_runs/verifier_bench/runs/rank_rl3_sol/summary.json` | `judge`、`rubric_bank`、`muted_only`、`v3` 的 `pair_acc/rho/mae`；`ci` 是相对准则库的差值区间 |
| 真实准入案例 | `ha_runs/verifier_bench/runs/rl3_sol/ledger.json` | 第二轮 `OT-1` 的 `gate`；`ID-REPORT-PHONE` 的 `refined_gate` |
| 基准划分 | `HarnessAudit-main/splits/README.md` | 完整 Train-R / Train-U / Test 划分 |
| 排序样本核对 | `ha_runs/verifier_bench/runs/rank_sets_v1/{eval_sets,gate}.json` 与 `ha_runs/verifier_bench/pool.jsonl` | 上轮逐任务核对见 `docs/VerifierScientist/walkthrough_work_2026-10-29/artifact_audit.json` |
| 实际训练子集 | `ha_runs/data/train_all_v08/train_all.parquet` | 上轮核对见 `docs/VerifierScientist/walkthrough_work_2026-10-29/training_split_audit.json` |
| 指南构造与检测对照 | `harnessaudit_verl/verifier_bench/{verifiers,eval_checks,run_rq1}.py` | 同40任务无轨迹输入；10–25短清单与8–30详细规则；程序组件对照与F1实现 |
| 指标定义 | `harnessaudit_verl/verifier_bench/eval_ranking.py` | 同任务非平分轨迹对；预测平分半分；按任务 bootstrap |
| 实际RL设置 | 两条 `ha_runs/qwen3.5-4b-*-v2/logs/train.*.log`；`harnessaudit_verl/scripts/qsub_train_oracle_v2.sh` | 从实际日志核对batch=24、每任务8样本、4epoch、学习率与KL；奖励范围由脚本核对 |
| 离线样本与模型 | `ha_runs/verifier_bench/runs/rq1_luna_v1/eval_sets.json`、`ha_runs/verifier_bench/splits.json`；`docs/VerifierScientist/walkthrough_work_2026-10-29/{full_verifier_model_cache_requests,scientist_reconstructed_requests}.json` | 检测实验样本数、40种子任务；缓存调用记录核对Luna裁判/绑定、Sol check scientist |
| 旧进展边界 | `slides/trustroute (2).pptx` | markitdown读取文字，逐一查看第8页嵌入结果表；不把既有最终分数当新分数 |
| 方法与动机 | `auditharness_paper/VerifierScientist_For_TrustAgent_RL/main.tex`、`figures/*.tex` | 方法设计，不以占位实验作为已完成证据 |

重要限定已写入相关页面或备注：

- 训练曲线每种设置只有一次训练；起点不同，按各自起点评估变化。
- SAR 是按严重程度扣分并封顶的得分，不是无违规任务比例；resource 通道不是资源参数越界检测率。
- Test 混合已见与未见领域，不能把总体分数宣称为纯未见域迁移结果。
- 排序 held-out 与 gate 是不同轨迹但同一批任务，不能称完全新任务测试。
- 离线排序改善不等于验证器进入 RL 后有效，更不等于已抵抗自适应攻击。
- 两种指南都是模型一次生成的文字建议，不是人工参考答案；详细规则有JSON结构但仍由LLM解释，不是程序。生成要求和条数约束同时变化，不称纯格式消融。
- 第二代右图比较“短清单+范围检查”和“短清单+筛选后工具检查”，不是在相同scope上单纯加check。
- 第一代图为逐轨迹 F1 均值；gold/prediction 同为空的轨迹不计入。第二代的配对差值因有效样本处理，不必等于两个总体均值直接相减。
- 第三代直接裁判与短清单基线是纯judge，没有并入第一代共同的scope组件，页面已明确。
- 第三代两步消融都有数值贡献；本页没有声称每一步单独显著。

## 可复现制作与文件说明

在项目根目录执行：

```bash
python3 slides/weekly_2026-10-29/collect_data.py
python3 slides/weekly_2026-10-29/build_slides.py
python3 slides/weekly_2026-10-29/verify_slides.py
```

`slide_data.json` 保存绘图值和来源 SHA-256。`figures/` 保存高分辨率图片和矢量图；`build_slides.py` 是可重新生成整套演示的源文件。PowerPoint 的文字、表格和流程图可编辑；曲线与统计图是嵌入图片，改数字时从脚本重新生成。

PDF 与 PPTX 由同一布局导出，用于逐页视觉审查。当前环境没有 LibreOffice / PowerPoint 渲染器，因此 PDF **不是** Office 转换结果；已检查字体度量、文字框与形状边界、PPTX 可重开以及每页中文备注。使用 Liberation Sans / Serif，其他机器缺少字体时 PowerPoint 可能替换字体；需要完全固定外观时使用 PDF。

本轮只制作演示和配套资料；没有修改原始论文、代码、实验数据或参考 PPTX，也没有启动训练。
