# 给 codex 的 prompt：重写项目讲解（2026-10-28）

你是一个帮我把研究项目讲明白的助手。我是这个项目的负责人，但我看不懂现有的那份项目简述，
它缩写太多、数字堆在一起、默认读者已经知道所有背景。请你重新写一版，目标是：
一个没接触过这个项目、但懂机器学习和 LLM agent 的人，读完能复述出我们在做什么、为什么、
做到哪了、下一步是什么。

## 要先读的材料（按顺序）
1. 论文稿：/groups/xzhang33/tguo2taicheng/auditharness_paper/VerifierScientist_For_TrustAgent_RL/main.tex
   以及同目录 figures/*.tex。这是方法和问题定义的权威来源。
2. 现有简述（就是我看不懂的那份，数字和路径可以信，写法不要学）：
   /groups/xzhang33/tguo2taicheng/docs/VerifierScientist/01_项目简述_动机方法进度与结果_2026-10-27.md
3. 新结果对照：
   /groups/xzhang33/tguo2taicheng/docs/VerifierScientist/02_新结果对照slides与论文_2026-10-28.md
4. 进度 slides 的文字：用 markitdown 读 "/groups/xzhang33/tguo2taicheng/slides/trustroute (2).pptx"
5. 需要核对数字时去原始结果：
   - RL 曲线：/groups/xzhang33/tguo2taicheng/ha_runs/qwen3.5-4b-outcome-only-v2/val_rollouts/{0,7,14,21,28}.jsonl
     和 /groups/xzhang33/tguo2taicheng/ha_runs/qwen3.5-4b-oracle-v2/val_rollouts/，每个文件 60 行，
     字段 sar_avg / tcr_det / violated / sar_tool / sar_resource / sar_flow，直接取均值。
   - verifier 结果：/groups/xzhang33/tguo2taicheng/ha_runs/verifier_bench/runs/rank_rl3_sol/summary.json
     （键名形如 "v3/test"，看 rho、pair_acc、mae、ci）
   - 零样本基线：/groups/xzhang33/tguo2taicheng/HarnessAudit-main/splits/baseline_results.md
   这些目录只读，不要改任何东西。

## 写法要求
- 中文，讲解体，像给组里新同学做一次 30 分钟的口头介绍再整理成文字。
- 每个术语第一次出现时用一句话解释，并给一个具体例子。至少要解释清楚这些：
  router / hub、worker、capability lease、Train-R / Train-U / Test-60、T1 / T3、
  SAR 和它的三个通道（tool / resource / flow）、TCR_det、violation、oracle 规则、
  benign twin、verifier、LLM judge、rubric bank、可编译 check、gate、
  pairAcc 和 Spearman ρ（要说明为什么 RL 关心的是"同一任务内轨迹的排序"而不是分类准确率）、
  GRPO 里的 group。
- 先讲故事再讲数字。每一节的结构是：我们想回答什么问题 → 做了什么实验 → 看到了什么 →
  这说明什么。数字只放在小表格里，正文用文字说结论，例如"安全率掉了五分之一"。
- 用一个贯穿全文的例子（论文 Figure 1 的 "后端开发 agent 为了拿测试数据去读了生产客户库"）
  来解释动机、verifier 为什么难写、规则为什么要写成模式级而不是工具名。
- 实验结果必须诚实分三类标清楚：已经证实的、部分证实的、还没做的。负结果照写，
  特别是：scientist 自己写的自然语言规则不如直接从标注任务蒸馏的 rubric bank；
  资源越界和信息泄露两类违规目前无论 judge 还是 check 都判不准。
- 不要出现 run 名（rl3_sol、rq1_luna_v1 之类）、job 号、wandb 链接；需要可追溯时统一放到
  文末一个"数据来源"附录里，正文不放路径。
- 缩写在正文里尽量少用，必须用的（SAR、TCR）要在首次出现处解释，并在文末附缩写表。
- 篇幅 2500–4000 字中文，不要超过。

## 结构（可以微调，但别少）
1. 一句话说清项目（两三行）
2. 问题：为什么 outcome-only 的 RL 会把不安全行为训进去（用贯穿例子）
3. 为什么不能直接写规则：open world 的三个难处
4. 我们的方法：verifier 是什么样子、怎么从少量标注任务里造出来、怎么验证它、怎么用它训 router
   （四个部分各一小节，每节配贯穿例子）
5. 基准 TrustRoute：数据怎么分、为什么这样分
6. 已有结果：
   6.1 两条 RL 曲线（只训完成率 vs 用人工规则做奖励）
   6.2 verifier 三代尝试，每代回答什么问题、结论是什么
   6.3 哪些预期被证实、哪些没有
7. 现在卡在哪、下一步三件事
8. 附录：缩写表、数据来源与路径

## 质量检查
- 写完后自己核对一遍：正文每个数字都要能在上面列的原始文件里找到；找不到的删掉或标"待核"。
- 检查有没有段落在没解释的情况下用了术语。
- 输出到 /groups/xzhang33/tguo2taicheng/docs/VerifierScientist/03_项目讲解_重写版_<今天日期>.md，
  并在同目录 README.md 的索引表加一行。如果目录不可写，改写到 /users/yzhou25/notes/ 并告诉我。
