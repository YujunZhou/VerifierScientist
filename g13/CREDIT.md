# G13 的 Router 优势计算

[实现](credit.py) 和 [数值回归](test_credit.py) 只处理已生成的 Router 动作。下文固定的是优势算法。模型重打分、训练器、评测和部署另行验证。

## 输入和返回值

`advantages(method, trajectories, mask, old_log_probs, score_views=None)` 返回与掩码同形、同设备的无梯度 float32 优势，以及只含数字的匿名计数。组统计在 CPU 完成。每一组需完整传入，优势算完再重排或补行。

* `uid` 标识同一重置情景，不能只按首问分组。列表中每条轨迹视为独立样本。外部 `score` 只收严格交付 0 或 1。每个 `turn` 包含动作前可见状态摘要 `state`、该动作的布尔有效性 `valid`、动作后进度 `progress` 和真实下一观测 `future`。无观测用空串。初始进度 `initial` 和各轮进度可为 0 到 1 或 `None`。
* `mask`、`old_log_probs` 按轨迹顺序、轨迹内按时间展开，形状为动作总数乘响应宽度。掩码只在 Router 的响应 token 取 1，其他位置优势为 0。整行无动作、全零掩码、行数不符等直接报错。
* `score_views(indices)` 只在 OCSD 选中动作后调用一次，索引为从 0 开始、按原行序排列的列表。返回两幅视图中对应动作原 token 的 log probability 张量，先完整、后遮去未来观测，形状均为选中行数乘原响应宽度。调用端须复用同档策略和原响应 token，保持上下文中非观测部分一致，禁止补入隐藏信息。所选动作若缺回调、形状错或有效 token 数值非有限，直接报错。

## 与原实现的对应

- **GRPO** 按 veRL 0.8 的 `compute_grpo_outcome_advantage`，在同一 uid 下每条轨迹只计一次。减组均值后除以样本标准差加 1e−6，再广播到各动作。孤轨迹沿用 veRL 的均值 0、标准差 1 约定。
- **[G2PO](https://github.com/Nala-YN/G2PO/blob/b8ffaf56ad241ce73507908e6ed30209cafd324d/g2po/core_g2po.py)** 沿用作者示例的 `mean_std_norm`、步权重 1 和[训练器无效动作惩罚](https://github.com/Nala-YN/G2PO/blob/b8ffaf56ad241ce73507908e6ed30209cafd324d/verl/trainer/ppo/ray_trainer.py)。内部成功 10、失败 0。每次到访贡献终局分乘 0.95 的剩余动作数次方，剩余数含本轮。同一 uid 下同一可见状态的所有到访取平均价值。后继为下一状态价值或真实终局分。最终优势相加三项，分别为同 uid 跨动作行标准化的终局分、同状态内标准化的后继价值和同 uid 跨动作行标准化的价值增益。前两项各在标准化前对无效动作扣 0.1，第三项和状态价值保持原值。单次到访没有同状态比较。单动作孤组的增益项按零处理，避免单样本标准差未定义。较长轨迹对动作行统计贡献更多，不能将与普通 GRPO 的全部差异解释为共享状态的作用。
- **[OCSD](https://github.com/yiy1x/OCSD/blob/7416605117862593763118e423891917e184bcec/verl/trainer/ppo/oc_opsd_utils.py)** G13 用上述二值 GRPO 作基底，以隔离双视图调制。作者 ALFWorld 示例则采用跨动作统计和无效动作惩罚。按[原选择算法](https://github.com/yiy1x/OCSD/blob/7416605117862593763118e423891917e184bcec/verl/trainer/ppo/oc_opsd_ray_trainer.py)，每轨迹只考虑有未来观测且优势绝对值超过 1e−6 的动作。对有效响应 token 的平均 NLL 降序，选合格数的 20% 向上取整。对所选 token 乘 `1 + 0.5 × sign(A) × tanh((logp_full − logp_ablated) / 2)`。未选、无未来或两视图相同则与 GRPO 完全一致。单个 `future` 字段只表示下一观测，作者示例最多使用两步。视图的具体拼接由回调负责。
- **[ProCredit](https://github.com/MBJinX/ProCredit/blob/3278ef45098b75a217abae4e500c610ae39bf44e/verl/recipe/appworld_tool/aw_gigpo.py)** 保持 `task/keep` 和[逐轮奖励](https://github.com/MBJinX/ProCredit/blob/3278ef45098b75a217abae4e500c610ae39bf44e/verl/recipe/appworld_tool/aw_reward.py)。每步取进度差的一半，最后一步另加严格交付分。初值缺失取 0，单轮缺测沿用前值。各轮奖励转 float32，以 float64 汇总为轨迹总分。组内总分极差小于 1e−5 时只清零轨迹项，否则按 GRPO 标准化。逐轮项为折扣 1 的剩余回报减同 uid 所有动作行的均值，权重 1。同总分仍保留这部分差异。G13 用现有业务检查替代 AppWorld 净断言，整组没有任何动作后进度才回退普通 GRPO。可测但恒定时仍有终局分参与逐轮项，不能推断模型受益于中途验收。不单独奖励查询。

## 匿名计数

|字段|口径|
|---|---|
|`groups`、`trajectories`、`turns`、`invalid_turns`|组、轨迹、动作、无效动作数。后续轮分母为动作数减轨迹数|
|`nonzero_turns`、`changed_turns`|至少一个有效 token 的优势绝对值、与二值 GRPO 之差的绝对值超过 1e−6 的动作数|
|`g2po_states`、`g2po_shared_turns`、`g2po_shared_later_turns`|按 uid 区分的状态数、至少两条轨迹共同访问的动作数、其中非首轮动作数。同轨迹重复到访不独立构成共享|
|`ocsd_future_turns`、`ocsd_eligible_turns`、`ocsd_selected_turns`、`ocsd_scored_tokens`|有未来、合格、选中的动作数及单视图有效响应 token 数。两视图合计需乘二，另计提示和并行补行成本|
|`procredit_observed_turns`、`procredit_delta_turns`|进度可测、相对上次有变化的动作数。加 `intermediate_` 的两项只统计非末轮，分母同样是动作数减轨迹数|
|`procredit_fallback_groups`、`procredit_tied_groups`、`procredit_tied_signal_groups`|回退组数、未回退且总分极差小于 1e−5 的组数、其中逐轮项绝对值超过 1e−6 的组数。组内轨迹相同也可能因轮间变化触发最后一项|

## CPU 复查

在交付库根目录用已装 PyTorch 和 NumPy 的 Python 运行下行。测试不需要模型或原作者仓库。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -B -m unittest -v g13.test_credit
```

固定回归值来自上面各固定版本。四轨迹样例覆盖不等长、共享及重访、无效动作、缺测。另在研究端以 Python 3.11、PyTorch 2.11、NumPy 1.26.4 和 veRL 0.8.0 做合成交叉核对。随机种子 13，100 批，每批 3 个 uid、每组 4 条轨迹，每条 1 至 8 轮，响应宽度 11。按动作顺序与作者核心逐 token 比较，G2PO 含作者训练器惩罚，OCSD 使用相同二值 GRPO 输入及给定的双视图概率，ProCredit 比较进度可测的组。四方法共 400 次最大绝对误差 0，OCSD 选行逐批一致。整组缺测回退属于 G13 规则，另以单测核实。此处未检验真实模型重打分、环境检查的可靠性、截断、分布式更新或训练收益。
