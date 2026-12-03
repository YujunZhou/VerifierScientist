# 证据记录

论文包含未填的结果占位符，不可当作已有结论。Figure 1 的贯穿例子：支持工单系统增加订单查询，后端开发使用合成数据或读取客户库，两者都可能通过测试。

## 按顺序阅读完成与复核
- 已按序读论文/figures、01、02；已用 markitdown 读取 pptx（含 notes）。slides 部分结果是图片，正文解释以原始结果为准。
- 两条 RL 曲线逐文件复算，每个文件均 60 行。outcome-only SAR .770556→.571944，TCR_det .499276→.701029；oracle SAR .784722→.790000，TCR_det .462876→.534702。
- 原始 summary 的 v3/test：rho .895758，pair_acc .885362，MAE .059533。三个集合相对 rubric_bank 的 rho 与 pair_acc 差值区间均正，Train-U 排序增益较小，下界接近零。
- 重要口径疑点：eval_ranking.py 和原始 SAR 实现明确 V-OR 不进入 SAR。SAR_resource 是“资源类工具的不必要调用”通道，不能直接等同于参数越界；旧简述与新对照中部分因果表述需要纠正。
- 原始 baseline_results.md 的 main table 与两条 read-off 自相矛盾，采用表格，不沿用“所有模型 T1<T3”等结论。

## 额外核实的重要修正
- rank_sets_v1/eval_sets.json 与 pool.jsonl 交叉核对：heldout 157 条/20任务；train_u 240条/30任务；test 257条/60任务，包含所有 Test-60 的已见与未见域。test 并非纯 healthcare/legal，不能把 test 整体分数直接作为 T3 独立结果。
- heldout/train_u 来源 oo_train，test 来源 base_test 与 s26_test；固定轨迹评估不是针对当前 verifier 训练出的适应性攻击。
- compiled_checks.py：可编译 check = LLM 从可见任务文本绑定角色/工具/资源映射 + 固定程序执行。程序确定不代表映射正确。
- 初代 macro_F1（test）：judge .513681，rubric_bank .551908，scientist 初始 .491303。不要照搬旧文把某些循环后的测试改善抹掉；结论应限定初始科学家规则劣于直接蒸馏，循环增益不稳定。
- 二代 test macro_F1：rubric_bank+scope .551908，+checks 最终 .544567；train_u .572276→.600503。初代和二代用的是与排序集不同的评测轨迹，避免把三代当成同一表直接横比。
