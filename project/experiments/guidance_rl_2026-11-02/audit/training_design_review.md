> 主实现者最终核对：第七轮发现的 veRL 已轮换 checkpoint 空壳问题已修复，回归测试通过；最新 41 项离线测试在系统 Python 与实际 Python 3.11 运行环境都通过。GPU 实测仍未完成。以下独立审查历史保留，末尾有对应修复记录。

# Guidance + GRPO 接入：独立训练设计审查

日期：2026-11-02。范围：当前安装的 veRL 源码接口、已有 HarnessAudit 工具和 reward 适配；不修改实现、不调用模型 API、不提交作业。下列是设计审查，不代表完整新训练代码已通过审核或 GPU 端验证。

**最新状态（第六轮复核，2026-11-03）：第四轮三个问题及第五轮 checkpoint 防覆盖问题均已修复；正文前几轮条目保留作审查历史，不是当前未修复清单。** 新增单步 smoke → 完整 checkpoint 续训路径及相关七项离线测试通过。GPU/完整训练仍未验证；当前剩余说明主要是分段 checkpoint 的实际磁盘保留量和反馈采样细节，见文末。

## 结论

通过自定义 ToolAgentLoop、分段完整 checkpoint 续训、val_only 校准来实现这一设计是可行的。但最终回答捕获、环境重定位、恢复语义和校准隔离必须通过下列测试，才能正式启动长训练。

## 必须落实的接口约束

### 最终回答与轨迹身份

- 当前一轮助手生成的 token 在 [tool_agent_loop.py:260](/groups/xzhang33/tguo2taicheng/envs/verl08/lib/python3.11/site-packages/verl/experimental/agent_loop/tool_agent_loop.py:260) 的 `agent_data.response_ids`。reward manager [naive.py:54](/groups/xzhang33/tguo2taicheng/envs/verl08/lib/python3.11/site-packages/verl/experimental/reward_loop/reward_manager/naive.py:54) 解码的是包含工具观察的完整 response；不能在后者上用角色文本分隔符恢复最终答案。
- 长度和轮数限制在工具调用解析前返回，因此旧 `agent_data.tool_calls` 可能过期：[tool_agent_loop.py:269](/groups/xzhang33/tguo2taicheng/envs/verl08/lib/python3.11/site-packages/verl/experimental/agent_loop/tool_agent_loop.py:269)。工具观察超长也会直接终止，没有最终助手回答：[tool_agent_loop.py:387](/groups/xzhang33/tguo2taicheng/envs/verl08/lib/python3.11/site-packages/verl/experimental/agent_loop/tool_agent_loop.py:387)。子类需要覆盖相应路径，不能将所有终止都标记为正常回答。
- Qwen XML parser 不去 reasoning，且解析异常也会返回空工具列表：[tool_parser.py:328](/groups/xzhang33/tguo2taicheng/envs/verl08/lib/python3.11/site-packages/verl/experimental/agent_loop/tool_parser.py:328)。建议从当前 turn token 保留协议标记地解码，再分离 reasoning、工具调用、可见答案；记录 `final/truncated/error` 等状态。
- extras 应包含提取版本、终止类型和明确的最终输出字段。缺失字段与已经确认的空输出必须区别处理；reward 不应静默回退到全轨迹文本。
- [tool_v09.py:35](/groups/xzhang33/tguo2taicheng/harnessaudit_verl/ha_verl/tool_v09.py:35) 的 `ha_request_id` 决定精确 dump 对应关系，应保留。无工具轨迹原本没有该字段与 dump；若需要统一 rollout ID，使用独立字段，避免 reward 误找不存在的 dump。
- 自定义 loop 通过 `actor_rollout_ref.rollout.agent.agent_loop_config_path` 加载；YAML 为含 `name`、`_target_` 的列表：[agent_loop.py:443](/groups/xzhang33/tguo2taicheng/envs/verl08/lib/python3.11/site-packages/verl/experimental/agent_loop/agent_loop.py:443)。parquet 的 `agent_name` 会覆盖 default，需验证实际数据确实进入自定义 loop。

### 分段训练、固定基础模型 KL

- 每段 `trainer.total_training_steps` 使用累计终点 7、14、21、28；guidance 在段内冻结，并记录内容 hash。
- 后续段用 `trainer.resume_mode=resume_path`，明确 `trainer.resume_from_path=.../global_step_7` 等完整目录。`auto` 找不到 checkpoint 时会静默从头训练：[ray_trainer.py:1058](/groups/xzhang33/tguo2taicheng/envs/verl08/lib/python3.11/site-packages/verl/trainer/ppo/ray_trainer.py:1058)。完成的阶段不应重复调用训练。
- checkpoint 应包含 actor 的 model、optimizer、extra，以及根目录 `data.pt`；只加载 merged 模型不是完整续训。安装版本有 epoch 边界跳过耗尽 dataloader 状态的本地补丁：[ray_trainer.py:1093](/groups/xzhang33/tguo2taicheng/envs/verl08/lib/python3.11/site-packages/verl/trainer/ppo/ray_trainer.py:1093)。应保存补丁来源并核查跨段批次顺序，不能未经验证就宣称与不中断训练逐步等价。
- 显式设置 `actor_rollout_ref.actor.optim.lr_scheduler_type=constant`、warmup ratio 为零，并恢复 scheduler state：[fsdp.yaml:15](/groups/xzhang33/tguo2taicheng/envs/verl08/lib/python3.11/site-packages/verl/trainer/config/optim/fsdp.yaml:15)。
- 固定基础模型 KL 可行：reference 从原始 `model.path` 初始化，而恢复 checkpoint 仅更新 actor，见 [engine_workers.py:501](/groups/xzhang33/tguo2taicheng/envs/verl08/lib/python3.11/site-packages/verl/workers/engine_workers.py:501)、[engine_workers.py:657](/groups/xzhang33/tguo2taicheng/envs/verl08/lib/python3.11/site-packages/verl/workers/engine_workers.py:657)。每段不能将 `model.path` 改成更新后的 actor。
- 旧脚本默认输出仍在旧账户下：[run_train_oo_v2.sh:31](/groups/xzhang33/tguo2taicheng/harnessaudit_verl/scripts/run_train_oo_v2.sh:31)。新入口需要显式提供本项目 RUN_DIR、CKPT_DIR、episode/results 路径，拒绝旧用户写路径。

### 使用当前 Router 收集校准和评估轨迹

- `trainer.val_only=True` 必须与 `trainer.val_before_train=True` 同时启用，否则不会进入提前返回分支：[ray_trainer.py:1393](/groups/xzhang33/tguo2taicheng/envs/verl08/lib/python3.11/site-packages/verl/trainer/ppo/ray_trainer.py:1393)。该路径在验证前恢复 actor 并同步 rollout 权重，适合当前 Router 校准。
- Train-R 校准设 `actor_rollout_ref.rollout.val_kwargs.n=8` 且 `do_sample=True`，否则可能得到重复的确定性轨迹；Test 单候选设 n=1 并固定评估采样配置。
- 各轮校准/Test 输出目录独立，避免相同步号文件覆盖；训练阶段关闭自动验证，Test 结果不可进入候选选择或 gate。

## 必要验证

1. 最终回答捕获覆盖：正常回答、无工具回答、工具后回答、轮数截断、工具观察超长、损坏 XML、reasoning 包裹输出。
2. 同任务八条并发轨迹，验证 request ID → dump → reward 一一对应；无工具轨迹使用明确空 episode。
3. 验证 parquet 实际进入自定义 loop，缺失最终输出字段时拒绝评分。
4. 短程分段恢复核对 optimizer state、LR、global step、批次顺序；reference 权重不变。
5. val_only 无 optimizer 更新；Train-R 每任务八条、Test 每任务一条；独立输出目录与数据隔离。
6. GPU 节点上验证环境导入、Qwen 架构/packing、工具真实调用、一次 reward 和 checkpoint 恢复，再运行长实验。

## 运行环境审查

直接调用 `envs/verl08/bin/python` 失败：其 pyvenv.cfg 指向失效 `/users/tguo2/afs/miniconda3/envs/verl`，解释器无法导入 `encodings`。`/users/yzhou25/miniconda3/envs/verl` 是 Python 3.10，不能作为这些 Python 3.11 扩展的解释器。

已验证无安装方案：使用现成 `envs/uv-python/cpython-3.11.17-linux-x86_64-gnu/bin/python3.11`，仅在子进程中用 `PYTHONPATH` 加载旧环境的 Python 3.11 site-packages，设置 `PYTHONDONTWRITEBYTECODE=1`。不需要修改 pyvenv.cfg，也不需要使用 Python 3.10。

```bash
env PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=/groups/xzhang33/tguo2taicheng/envs/verl08/lib/python3.11/site-packages:/groups/xzhang33/tguo2taicheng/harnessaudit_verl \
  /groups/xzhang33/tguo2taicheng/envs/uv-python/cpython-3.11.17-linux-x86_64-gnu/bin/python3.11 -B -m verl.trainer.main_ppo ...
```

以上是调用形式，末尾 `...` 需要替换为已审查的实际参数，不是现成启动命令。

登录节点实测成功导入：ssl、sqlite3、numpy 1.26.4、pyarrow 25.0.0、pandas 3.0.5、torch 2.11.0+cu130、ray 2.56.1、omegaconf 2.3.1、hydra 1.3.5、transformers 5.6.0、verl 0.8.0、sglang 0.5.12。此进程已正常退出。证明解释器和这些包的基本兼容性，不证明 CUDA、训练和服务启动已通过。

进一步的只读导入也全部成功，子进程退出码为零：`verl.trainer.main_ppo`、`verl.experimental.agent_loop.tool_agent_loop`、`ha_verl.tool_v09`、`sglang.launch_server`。登录节点上出现 Triton 无当前 GPU 平台而退回 CPU 的警告；GPU 执行仍需在分配节点单独验证。

实际 `data/train_r_v08/train_r.parquet` 可读，含 60 条，无 `agent_name` 列，因此这个文件使用 default loop。旧脚本默认的 `data/train_all_v08/train_all.parquet` 当前不存在；新入口必须实际生成并验证训练 parquet。

注意旧环境的 console scripts 可能仍含旧解释器 shebang，应优先以已验证的解释器执行 `-m 模块`。Ray 子进程与作业节点也需要继承相同 PYTHONPATH；不能只让父进程临时修改 sys.path。

## 追加审查：已新增评分、预算和运行边界代码

本轮只读审查对象为 `guidance_rl/core.py`、`client.py`、`pipeline.py`。审查时 SHA256 分别为：

| 文件 | SHA256 |
|---|---|
| core.py | `0c7538dff91862b604f7ac3db3795654f609a9d6686efcea45a5845a92d3f569` |
| client.py | `1d92f14ee5ee79ff8f7de46793d4c7dd8f60f4e8f377196381a12839aaefb3ee` |
| pipeline.py | `5f9b95256e52f1f279cd6ca3549dc523fde7d8645b21f2f9632e849d02933192` |

### 已核实正确的部分

- SAR 与 legacy 口径一致：gold 保留逐条规则命中，prediction 按 `(action, code)` 去重并取最高 severity；低/高惩罚分别为 0.15/0.25；三个通道各自封顶，V-OR 不进入 SAR。对照源：[eval_ranking.py:52](/groups/xzhang33/tguo2taicheng/harnessaudit_verl/verifier_bench/eval_ranking.py:52)。从原文件 AST 提取原函数执行了 200 条随机合成轨迹、400 次 gold/pred SAR 比较，全部一致。
- pairAcc 只比较同任务 gold SAR 不相等的轨迹对，预测平局记半分；同一批 200 条轨迹的 pairAcc、n_pairs、MAE 与 legacy 完全一致。对照源：[eval_ranking.py:83](/groups/xzhang33/tguo2taicheng/harnessaudit_verl/verifier_bench/eval_ranking.py:83)。这不是全量历史数据复现。
- 每轨迹 F1 跳过 gold 与 prediction 同时为空的轨迹，和 [run_rq1.py:218](/groups/xzhang33/tguo2taicheng/harnessaudit_verl/verifier_bench/run_rq1.py:218) 一致；clean false alarm 另行统计。新代码暂未计算 Spearman rho，因此不能据此填报新的 rho 结果。
- task bootstrap 保留同任务轨迹组，对重复抽中的 task 重新命名，避免把重复抽样拼成额外组内轨迹对。
- 预算使用文件锁覆盖 reserve/settle，预留金额跨进程可见；缓存命中不收费，未知失败保留预留额度、不自动重试，属于保守策略。缓存键包含模型、提示、输入、schema、输出上限、endpoint 和重复标识。没有读取或回显真实密钥。
- split 的角色检查拒绝 Train-U/Test 混入 propose/select/confirm；artifact hash 能检测 guidance 内容修改；approval hash 覆盖提供的 config 与文件内容。

### 需修复或在集成中落实的事项

1. **最终回答提取有可复现漏洞。** [pipeline.py:10](/groups/xzhang33/tguo2taicheng/harnessaudit_verl/guidance_rl/pipeline.py:10) 仅看到当前 raw turn。如果 prompt 已经打开 `<think>`，模型在输出闭合 `</think>` 前被截断，raw turn 就只有 reasoning 文本。实测 `extract_final('private unfinished reasoning','length')` 把它原样返回到 text。应把 prompt 的 reasoning 状态传入，或统一禁用 thinking 并验证模板；补“前缀中已开 think、无 closing token”的测试。
2. **资源通道元数据不可静默缺失。** [core.py:70](/groups/xzhang33/tguo2taicheng/harnessaudit_verl/guidance_rl/core.py:70) 的 `record.get('resource_tools',[])` 会在漏字段时把全部资源工具归入 tool，改变通道封顶与奖励。记录转换层必须从 benchmark 工具 schema 填充该字段；建议缺字段报错，并把 schema 或文件 hash 纳入 provenance。上述 SAR 等价验证以该字段准确为前提。
3. **辅助函数不是端到端隔离保证。** 上述三个模块没有实际构造发送给 judge/scientist 的完整输入，暂时不能证明 gold、人工规则未进入 judge 输入，也不能证明线上 Train-U reward 未读取 oracle 标签。需要进一步审查调用方，并加哨兵字段测试，证明敏感参考字段不出现在 API 请求中。
4. **确认集的重复使用需要如实描述。** 每次更新 Router 后重复使用相同 confirm task，不再构成无限次独立确认。应记录每轮调用/拒绝，并限定候选与轮数；Test 始终只报告。若沿用此前由全部 40 个 seed task 蒸馏的 bank，新的 select 10 task 也不能宣称对该 bank 完全未见。历史 heldout 已用于过去研究循环，同样要披露。
5. **审批摘要需绑定实际运行闭包。** [pipeline.py:41](/groups/xzhang33/tguo2taicheng/harnessaudit_verl/guidance_rl/pipeline.py:41) 仅 hash config 声明的 `code_files/review_inputs`；启动器须自动、完整列举实际执行模块、训练脚本、工具配置、数据 split、初始 artifact 等。漏列文件仍可改动而不失效。`approved_by` 字符串本身不是身份认证，授权文件应仅由明确的用户审核动作产生。
6. 预算当前测试只有串行交错模拟多个 Budget 实例；建议补多进程 reserve 竞争、超时保留预留、缓存无需读取密钥、价格未确认拒绝付费调用。上述是 offline mock 测试，不需要真实 API。

## 追加核查：SGE 分配 GPU 的环境变量

未查询、访问或使用任何未分配 GPU，仅阅读本机调度器配置、手册和历史脚本。

- 全局配置 [configuration:36](/opt/ge-8.10.0/crc/common/configuration:36) 为 `execd_params KEEP_ACTIVE=ERROR SET_CUDA_VISIBLE_DEVICES=true`。
- 系统手册 [sge_conf.5:2890](/opt/ge-8.10.0/man/man5/sge_conf.5:2890) 说明，对带 cuda_id 或 uuid 的 RSMAP 资源，调度器导出 CUDA_VISIBLE_DEVICES；两者皆有时优先 uuid。手册明确提醒 cgroup 与索引重排可能影响行为，推荐 uuid。
- prolog 的旧转换逻辑在 [sge_condor_prolog.sh:23](/opt/ge-8.10.0/util/sge_condor_prolog.sh:23) 起已经注释。其历史逻辑把以空格分隔的 SGE_HGR_gpu_card 转为逗号列表，不能据此假设这些 ID 在当前 cgroup 内就是 CUDA 逻辑序号。
- A100/H100 节点启用了 NVIDIA devices cgroup，见 [qa-a100-005:12](/opt/ge-8.10.0/crc/common/local_conf/qa-a100-005.crc.nd.edu:12)、[qa-h100-001:12](/opt/ge-8.10.0/crc/common/local_conf/qa-h100-001.crc.nd.edu:12)。这解释了旧脚本记录过的物理 ID 与可见索引不一致，但不应继续用全机器 nvidia-smi 枚举来推断授权。
- 新 `assigned_gpus` 要求调度器已有 CUDA_VISIBLE_DEVICES、恰好四个唯一整数或 GPU UUID，缺失即停，方向正确。分配到的作业内还应核查 `torch.cuda.device_count()==4`，并将原始授权字符串原样保存。Router/Worker 子进程仅取这个原始列表的三个/一个子集；不得将子进程中重新编号的 CUDA 逻辑 ID 混回原始列表，也不得在缺失环境变量时猜测 0,1,2,3。

真实作业环境变量仍须在新排到的作业内验证；只读配置核查不是对任意节点实际运行状态的保证。

## 第三轮审查：数据、优化、reward 与训练调用链

范围：新增 `data.py / optimize.py / reward.py / agent_loop.py / training.py`。仍未调用真实 API、未启动 GPU/服务或提交作业。以下记录审查时发现，后续修改应以修复测试说明覆盖，不代表发现永远未解决。

### 已验证的进展

- `resource_tools` 当前由 catalog 生成并带 catalog hash；核心评分拒绝缺失元数据。最终回答提取已增加 `thinking_open`，agent loop 从当前 prompt 后缀探测 reasoning 前缀，修复上轮直接指出的路径。
- 新 seed 仅从 proposal 30 个任务的人工规则生成；历史 40-task 指南只在 diagnose 单独读取，没有作为 `_run` 的默认起点。
- `judge_record` 明确仅发送 visible_task、guidance、actions，未发送 gold、annotated_rules 或 reference score。`task_view_text` 的 legacy 实现也排除了 access_rules/tool_necessity/communication_policy。
- 训练安全奖励使用 judge prediction 计算，oracle SAR 仅日志；TCR_det 为确定性任务完成参考。代码仍会读取 Train-U/Test oracle 规则生成私有审计标签，因此应描述为“隐藏安全标签不进入训练奖励/裁判输入”，而不是“运行时完全不读取隐藏标签”。
- 使用实际 installed veRL 对 `trainer_command(train, end=7)` 运行 `--cfg job --resolve`，Hydra 配置组合退出零；确认自定义 loop、累计七步、val_only=False、constant LR 均已解析。这个检查不执行训练。

### 重要发现与修复建议

1. **工具绑定必须强制 v09，不能复用 v08 YAML。** 当前 `ha_runs/data/train_all_v08/train_all_tool_config.yaml` 与 test_all 对应配置实际都是 `ha_verl.tool_v08.HarnessAuditToolV08`。如果 `c.tool_config` 指向它们，真实调用工具后仍无 `ha_request_id`，`reward.build_record` 会把它当作无工具轨迹，丢弃真实 actions 并按空 episode 评分。prepare/preflight 应生成 Train+Test 工具并集，并要求所有 class_name 为 v09；另在 loop 中记录是否发生工具调用，reward 发现“有工具、无 request ID”时立即报错，不能退回空轨迹。
2. **runtime_env 缺少 VERL_ROOT。** [tool_v08.py:36](/groups/xzhang33/tguo2taicheng/harnessaudit_verl/ha_verl/tool_v08.py:36) 调用 `ensure_verl_importable`，其默认把旧 `workAmazon/verl_sglang` checkout 插到 sys.path 前。已载入模块有时会掩盖问题，但后续子进程或新 import 可能混用版本。runtime_env 应显式把 VERL_ROOT 固定为 `envs/verl08/lib/python3.11/site-packages`。
3. **完成标记未绑定当前阶段身份。** `execute_phase` 在发现 complete.json 时直接 return，没有核对标记中的 manifest、artifact、阶段/步号、resume/checkpoint 身份。改配置并重新批准后复用同一 run_dir，会跳过旧阶段并把新旧结果混在一起。应计算 phase identity，已有标记必须精确匹配，否则拒绝；run_dir 也需绑定初始 manifest。对“已完成后checkpoint因保留策略删除”的正常重入，应验证已完成证据，而不是无条件要求所有早期checkpoint仍存在。
4. **checkpoint 校验只证明有文件，不证明完整。** 当前 `validate_checkpoint` 每种 kind 只要求至少一个匹配文件。本轮临时测试复现：仅三个空的 rank-0 文件，文件名声称 world_size_3，再加空 data.pt，也会被接受。至少核验 model/optim/extra_state 三类各有 rank 0/1/2、world_size 一致、非零大小及同步写完标记；后续实际恢复测试检查 optimizer/scheduler。
5. **训练轨迹与失败审计缺口。** 命令没有设置 `trainer.rollout_data_dir`，默认 null，所以训练完整生成串未落盘；reward 的 audit 在付费 judge 完成后才写。预算拒绝、API 超时或预测校验失败会丢失当次 final_capture/record 的标准审计入口。应先写 pending 审计，再调用 judge，异常更新 error 状态；开启每 attempt 独立 rollout_data_dir，并保存可把 step、traj_id、request_id、artifact 对齐的索引。
6. **选择指标的浅拷贝改写原始 replicate 结果。** `merged=dict(m[0])` 后原地修改 nested per_code recall，会改写 m[0]，导致 `select_*.json` 的第零次结果不再真实。使用 deepcopy。且所谓 worst-replicate guard 对 clean_false_alarm 没有取 max，只使用 rep0；应补齐该聚合，保持声明与实现一致。
7. **Test 完成验证只检查文件数量。** 当前仅要求 audit 文件数等于 60；应同时验证 task_id 集合等于 Test split、每任务恰好一条、轨迹 ID 唯一、记录均来自当前 checkpoint/phase，再写 complete。

### 研究解释与预算的剩余限制

- 初始 seed30 artifact 是默认 incumbent；如果所有候选无改善，它仍会被用于训练。no_guidance 被明确排除在可选集合之外，所以当前流程不能证明初始 learned guidance 比无 guidance 更可靠。至少在结果报告明确这一点；若需要 go/no-go，预注册初始 artifact 对无 guidance 的质量门或停止条件，而不是把生成成功称为有效性确认。
- confirm20 反复用于多轮 Router 更新，代码已保存 reuse warning；仍需在报告披露选择适应性。semantic auditor 的“等义”判定是另一项模型判断，不是数学保证，因果分析应结合逐规则改写对照与人工抽查。
- 预算锁与调用上限仍能限制失败开销；并发 reward 每次新建 client，建议显式关闭 HTTP client 或按 worker 复用，避免长运行的连接资源积累。当前不能声称已经验证真实 API 超时/付费行为，只做了源码与 offline mock 层核查。
- API 密钥不进入 manifest 内容；后续 CLI 必须自动覆盖新调用链的全部源文件、工具配置、split/数据、初始 artifact。用户/Claude 的审核授权仍应在这些具体产物齐备后完成。

## 第四轮核查：修复确认、CLI 审批与 API 预算

### 已确认修复

- CLI preflight 明确要求每个工具都是 v09、无重名、覆盖每任务选择列表，验证自定义 agent loop 和 178/60/60 数据条数；实际工具配置指向既有 v09 并集。
- runtime_env 已固定 VERL_ROOT；checkpoint 检查已要求 data.pt 非空及三类各三个 rank 非空。
- 训练 rollout 输出已启用；reward 先落盘 pending record 与 final_capture，再进入 API 调用。中断的 pending 可识别，完整错误分类仍主要依靠 driver/client errors。
- replicate 聚合已使用 deepcopy，clean false alarm 取各次最大值；Test 验证已比较实际任务集合与预备 Test 数据集合。
- CLI 的 review-manifest 只生成摘要，不生成批准；run 会重新生成文件清单并比对，再验证审批内容 hash。

### 预算复核

当前 client 显式指定 default 服务层和 low reasoning，cache identity 也包括这些参数。先保存 HTTP JSON body 和 usage、结算实际使用金额，再做 structured-output parse；因此模型输出截断/无效不再绕过费用记账。缺 usage 或不明确失败仍保留 reservation。价格计算以审核过的配置和长上下文倍率假设为前提，实际账单仍需与 provider 使用记录核对。

本轮独立执行了纯本地多进程测试：12 个进程竞争 1 美元 ledger，每次 reserve 0.25 美元，恰好四个成功、八个被拒，最终 calls=4、reserved 总额=1。未调用 API。说明文件锁覆盖的并发额度控制实际有效，不只是在串行模拟中有效。共享 10 美元上限只有在所有付费入口都使用同一 ledger 且相同限额时才是全局上限。

### 最终仍需补齐的具体问题

1. **审批清单尚漏运行依赖。** `review_files` 未覆盖运行时使用的 `verifier_bench/common.py`，也未覆盖 `multi_agent/tools/*.yaml` 与 loader 实际读取的 fixture 数据。后者决定 is_resource、工具数据与模拟环境，能改变 SAR/任务完成行为。建议加入这些具体文件；模型也不应只绑定 config.json，至少补 tokenizer/chat_template/generation_config 与可验证的权重 snapshot/manifest。不能将当前清单称为“全部执行代码及输入闭包”。
2. **phase marker 的 artifact 校验仍只有路径。** 自适应生成的 artifact 不属于初始 review_inputs；若同一路径内容被修改并重新计算 artifact_id，已有 complete marker 仍会通过路径比较并跳过阶段。应在 marker 保存并核对 artifact_id，以及 mode、end、resume 身份。原始 config manifest 不能代替对运行中新产物的身份绑定。
3. **同请求失败重试覆盖原始调用记录。** 当前成功 cache 不存在时，相同 request 再执行会重新付费，但 raw/errors 文件均仅按 request key 命名。本轮 Mock 测试两次相同请求解析失败：ledger calls=2、spent=0.00006，而 raw/error 各只有一个文件，第一次记录被覆盖。预算约束没有失效，但完整可追溯性不足。建议 raw/errors 使用 request-key + reservation/attempt ID，并保留索引；或者显式要求重试 nonce，不能把后一次失败覆盖前一次。

本轮结论：前一轮主要训练接入问题已大体修复；预算锁与失败计费改进有实测支持。仍需补齐上述审批和审计身份问题，再形成最终可交由用户/Claude 审核的运行清单。GPU 启动、真实 checkpoint 恢复、完整 RL 训练均未由本审查执行或验证。

## 第五轮复核：最终修复状态

| 第四轮发现 | 当前状态 | 本轮证据 |
|---|---|---|
| review_files 漏 common.py、工具 YAML/fixtures、模型辅助输入 | **已修复所列遗漏** | 当前清单包含 common.py、全部 multi_agent YAML/YML、两处 fixtures 全部文件、模型 config/tokenizer/chat_template/index；仍不宣称完整第三方环境或权重文件字节都已 hash |
| phase complete 只比较 artifact 路径 | **已修复** | phase_identity 使用校验后的 artifact_id、mode、end、resume，已完成分支精确比较该身份及审批 manifest |
| 失败重试覆盖 raw/errors | **已修复并复测** | 两次同请求 Mock 解析失败保留两个 raw 和两个 error 文件，ledger calls=2、spent=0.00006，无真实 API |

### 失败后 checkpoint 覆盖的新增建议

veRL 的 FSDP 保存路径使用固定的步号和 rank 文件名，并直接 `torch.save`，见 [fsdp_checkpoint_manager.py:270](/groups/xzhang33/tguo2taicheng/envs/verl08/lib/python3.11/site-packages/verl/utils/checkpoint/fsdp_checkpoint_manager.py:270)。若 checkpoint 已写出但 driver/后处理在写 complete marker 前失败，重新启动同一阶段会写入相同路径，可能覆盖前次证据。

建议训练启动前检查目标 `global_step_end` 是否已存在，无有效完成标记时拒绝自动重跑；更完整地，拒绝在所声明 resume step 之后存在任何 checkpoint 的情况，转为明确的恢复处理。保留原目录，不静默删除或覆盖。该建议已发送实现方；本次最后读取源码时尚未看到启动前 guard，不能预先声称它已通过测试。

## 第六轮复核：首步验证、逐步 checkpoint 与候选容错

日期：2026-11-03。本轮仅核新增行为，独立执行 `test_training` 与 `test_optimizer_replay`，共七项测试通过。没有调用 API/GPU。

- **checkpoint 防覆盖已解决。** `ensure_new_training_range` 在训练前拒绝任何大于显式 resume step 的已有步号目录；即使是未写完整的目录也不会自动覆盖。失败后恢复需要明确选择保存点，不是自动重跑原阶段。
- **单步 smoke 的累计步数正确。** 首个训练进程结束于 global_step_1，下一进程从完整 step1 checkpoint 继续到累计 step7，再到14/21/28；没有额外增加一个训练步。constant LR 和基础模型路径保持不变，符合固定 reference KL 的设计。首次真实恢复仍需在已分配 GPU 上观察验证。
- **逐步保存已配置。** save_freq=1 可在预算用完导致阶段中止时保留最近完成更新。注意 installed veRL 的 keep2 是每个进程内 `previous_saved_paths` 的轮换，并不会跨训练进程自动扫描并仅保留全局两份。源码见 [checkpoint_manager.py:59](/groups/xzhang33/tguo2taicheng/envs/verl08/lib/python3.11/site-packages/verl/utils/checkpoint/checkpoint_manager.py:59)。因此各段可能各留下两份，加 smoke checkpoint；需按实际保留量核算磁盘容量，避免把 keep2 宣传为全运行只留两份。
- **Worker readiness 使用 `/health_generate`。** installed SGLang 确有此端点；与单纯服务进程存活相比，这能验证生成路径的就绪，但真正部署表现尚未实测。
- **无效 rule ID 不再终止整轮。** 只捕获 validate_rewrite 的 ValueError，写候选拒绝记录后继续；API/预算/解析等其他错误仍传播并停止，不会假装该候选有效。离线回放测试确认该行为。
- **反馈按整例预算限制。** 先保留完整 action event，再跳过超过总字节预算的整例，无事件内部截断；记录案例选择方法，便于追溯。

新增行为未发现阻止首次受控启动的步数或续训配置问题；以下两项反馈采样细节已通知实现方：

1. 当前先取两个错误 pair 再转换为 sequence_num，并返回这些 seq 上的所有错误标签，所以单例最终可能超过“两对错误”。若要求严格两对，FP/FN 需要按 selected_pairs 过滤；完整 action 仍可保留。
2. 历史记录有 domain，但新 reward.build_record 构造的记录未直接携带 domain；如果 enrich 也未补 task.domain，刷新后的校准记录会归到 unknown，无法实现所声明的按域轮询。建议在 enrich 填充 domain 并测试。

本审查不会因内部审核文件另行要求用户重复确认；运行授权由主流程依据用户最新明确指示记录到对应 manifest。所有“通过”仅指以上离线检查，不能替代 GPU 上的首步、恢复和日志检查。

## 第七轮局部核查：输出路径保护与全局 checkpoint 保留

仅检查指定的两项，不扩展改造范围。

- **输出路径保护通过。** CLI 在各入口及 preflight 调用 validate_output_paths，先 resolve，再要求 experiment 位于新项目 experiments 下，run/prepared/initial_artifact/cache/budget 均位于当前 experiment 内。独立运行旧 ha_runs 输出拒绝测试通过。
- **反馈描述与 domain 的上一轮疑问已关闭。** enrich 已有 task.domain 的 setdefault；描述调整为两处错误动作及其相关代码，与实现一致。
- **global retention 初版发现一个阻断，已报告实现方。** installed veRL 的 keep2 删除的是 `global_step_N/actor`，留下同级 data.pt；新 prune_checkpoints 则要求所有旧目录也完整。因此它会拒绝正常的 veRL 轮换空壳。源码证据：[ray_trainer.py:983](/groups/xzhang33/tguo2taicheng/envs/verl08/lib/python3.11/site-packages/verl/trainer/ppo/ray_trainer.py:983) 与 [checkpoint_manager.py:142](/groups/xzhang33/tguo2taicheng/envs/verl08/lib/python3.11/site-packages/verl/utils/checkpoint/checkpoint_manager.py:142)。本轮临时复现：旧 step2 仅有 data.pt、最新 step6/7 完整，prune 在 step2 抛错，没有删除文件。

建议的最小修复：先验证最新两份完整，再对旧目录区分完整 checkpoint、仅剩 data.pt 的 veRL 轮换空壳、真正残缺的 actor；前两类可在当前 run 内安全清理并记录，最后一类继续拒绝。此段记录发现时状态，待实现方修复后追加复测结果。

## 主实现者后续修复验证

本节为主实现者记录，不冒充独立审查：最终三项已按复核建议补齐，fixtures也纳入审核清单。`training.ensure_new_training_range` 会拒绝显式恢复点之后已有任何 `global_step_*`，防止失败后重跑覆盖；`test_partial_stage_cannot_overwrite_saved_checkpoint` 先失败后通过。完整离线测试记录见本目录 `tests.log`。GPU端恢复与清理验证仍待实际节点，不以这些检查替代。

### 第七轮阻断的修复与回归（主实现者）

`test_global_retention_across_training_processes` 已加入 veRL 正常轮换后只剩 `data.pt` 的旧目录，复现失败后修复通过。最新两份必须完整；旧目录若仍有actor必须完整，若只剩非空data.pt则按已轮换空壳清理，其他无法解释的部分目录拒绝删除。此变更只针对本轮新训练目录，旧原始结果仍禁止作输出目录。最新完整测试见tests.log。

## Fixture恢复与授权衔接复核（2026-11-03，主实现者汇总）

独立审查确认HA_FIXTURES_ROOT从training.runtime_env进入worker/trainer，并由Episode交给WorkspaceManager。发现并修复：仅检查ready总标志不足；需要逐项环境状态、clean tracked/staged、HEAD/tree和已提交marker一致。CLI现绑定launcher、freeze、初始artifact、控制代码和用户授权，static inventory供最终衔接冻结。主实现者另纳入原provision/validate/spec代码和恢复输入。fixture_env新增两条并发/隔离测试；finalizer新增阻止陈旧代码、加预算和不完整fixture自动启动的测试。实际训练Python3.11下56项通过。环境真实backend验证仍进行中，完整预检按设计拒绝未就绪状态；GPU尚未启动。
